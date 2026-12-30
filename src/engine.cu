// whizzfer engine: loading, GPU placement, CUDA graphs and every forward pass (see engine.h for the public API).
//
// Map of this file (search for the "// ----" banners):
//   CPU dequantization ........ GGUF rows the host needs at load time (embeddings, repacking)
//   Engine::Impl .............. all state: weights per layer (Layer), buffers, streams, graphs, caches
//   Impl::Impl / alloc_buffers  loading: reads the GGUFs, decides the split (which layers' routed experts go to the
//                               second GPU), uploads weights, allocates caches sized by max_ctx
//   launch helpers ............ one decode step: enqueue() records the main GPU's sequence, enqueue_dev1() the second
//                               GPU's; layer_moe/remote_moe hand a layer's experts to the second GPU through pinned host
//                               memory and device-side flags; captured as one CUDA graph per GPU
//   chunked prefill ........... prompt reading: prefill_chunk() runs up to 1,024 tokens per pass on int8 tensor cores
//                               (mmq), then selftest() compares those kernels with the decode ones
//   cache kernel launches ..... l_* helpers that pick the fp16 or int8 attention cache / fp16 or fp32 pooled keys
//   hot experts, moe_test ..... optional expert copies on the main GPU and the check of the dedup MoE kernels
//   MTP head and verify passes  speculative decoding: load_mtp, enqueue_v (a verify pass of NT tokens, bit-identical to
//                               NT steps), the draft rows and their confidence, run_verify
//   public API ................ Engine:: methods (reset, step, prefill, spec_begin / spec_step, debug helpers)
//
// Kernels live in kernels_decode.cuh (one token), kernels_prefill.cuh (many tokens), kernels_verify.cuh (verify passes
// and the MTP head) and kernels_moe.cuh (MoE kernels that read each expert once per pass); weight formats in quant.cuh.
#include "engine.h"
#include "gguf.h"
#include "vision.h"
#include "kernels_moe.cuh"
#include "kernels_sample.cuh"
#include "kernels_batch.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <functional>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <stdexcept>
#include <map>
#include <set>
#include <string>

#define CK(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorString(e_), __FILE__, __LINE__, #x); \
            throw std::runtime_error("cuda");                                                              \
        }                                                                                                  \
    } while (0)

namespace {

// ------------------------------------------------------------------ CPU dequantization (embedding rows)
float h2f_host(uint16_t h) {
    uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023, f;
    if (e == 0) {
        if (m == 0) f = s << 31;
        else { e = 127 - 15 + 1; while (!(m & 1024)) { m <<= 1; --e; } m &= 1023; f = (s << 31) | (e << 23) | (m << 13); }
    } else if (e == 31) f = (s << 31) | 0x7f800000 | (m << 13);
    else f = (s << 31) | ((e + 112) << 23) | (m << 13);
    float r; memcpy(&r, &f, 4); return r;
}
uint16_t rd16(const uint8_t* p) { return (uint16_t)p[0] | ((uint16_t)p[1] << 8); }

// Host dequantization (load time): scale_min_k4_h, deq_q4_k, deq_q5_k and deq_iq4_nl follow ggml's
// get_scale_min_k4, dequantize_row_q4_K / q5_K / iq4_nl and its kvalues_iq4nl table (ggml-quants.c, ggml-common.h),
// MIT License, Copyright (c) 2023-2026 The ggml authors; see THIRD_PARTY_NOTICES.md.
void scale_min_k4_h(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
void deq_q5_k(const uint8_t* b, float* y, int n) {
    for (int sb = 0; sb < n / 256; ++sb, b += 176) {
        const float d = h2f_host(rd16(b)), dmin = h2f_host(rd16(b + 2));
        const uint8_t* sc = b + 4; const uint8_t* qh = b + 16; const uint8_t* ql = b + 48;
        int is = 0; uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            int s, m; scale_min_k4_h(is, sc, s, m); const float d1 = d * s, m1 = dmin * m;
            scale_min_k4_h(is + 1, sc, s, m); const float d2 = d * s, m2 = dmin * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
            ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
        }
    }
}
void deq_q4_k(const uint8_t* b, float* y, int n) {
    for (int sb = 0; sb < n / 256; ++sb, b += 144) {
        const float d = h2f_host(rd16(b)), dmin = h2f_host(rd16(b + 2));
        const uint8_t* sc = b + 4; const uint8_t* q = b + 16;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            int s, m; scale_min_k4_h(is, sc, s, m); const float d1 = d * s, m1 = dmin * m;
            scale_min_k4_h(is + 1, sc, s, m); const float d2 = d * s, m2 = dmin * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4) - m2;
            q += 32; is += 2;
        }
    }
}
void deq_q8_0(const uint8_t* b, float* y, int n) {
    for (int i = 0; i < n / 32; ++i, b += 34) {
        const float d = h2f_host(rd16(b));
        for (int j = 0; j < 32; ++j) *y++ = d * (int8_t)b[2 + j];
    }
}
const int8_t kv_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
void deq_iq4_nl(const uint8_t* b, float* y, int n) {
    for (int i = 0; i < n / 32; ++i, b += 18) {
        const float d = h2f_host(rd16(b));
        for (int j = 0; j < 16; ++j) { y[j] = d * kv_iq4nl[b[2 + j] & 15]; y[j + 16] = d * kv_iq4nl[b[2 + j] >> 4]; }
        y += 32;
    }
}
void deq_row(uint32_t type, const uint8_t* row, float* y, int n) {
    switch (type) {
        case T_Q5_K: deq_q5_k(row, y, n); break;
        case T_Q4_K: deq_q4_k(row, y, n); break;
        case T_Q8_0: deq_q8_0(row, y, n); break;
        case T_IQ4_NL: deq_iq4_nl(row, y, n); break;
        case T_F32: memcpy(y, row, n * 4); break;
        default: throw std::runtime_error(std::string("deq_row: unsupported type ") + type_name(type));
    }
}

struct DT {  // device tensor
    const uint8_t* d = nullptr;
    uint32_t type = 0;
    int64_t ne[3] = {1, 1, 1};
    int row_bytes = 0;
    size_t estride = 0;  // bytes per expert (3D tensors)
    const float* f() const { return (const float*)d; }
};

struct Layer {
    bool recur = false;
    DT hc_an, hc_adi, hc_aup, hc_fn, hc_fdi, hc_fup;
    DT qkvz, ba, conv, dt, a, ssm_norm, ssm_out;
    DT wq, wk, wv, wo, qn, kn;
    DT iq, ik, iqn, ikn;  // QSA indexer
    DT ple_key, ple_val, ple_nk, ple_nq, ple_nc, ple_conv;
    DT router, sg, gate_e, up_e, down_e, gate_s, up_s, down_s;
    int moe_dev = 0;       // 0: dev0, 1: dev1
    int attn_idx = -1;     // index into the KV cache
    int gdn_idx = -1;      // index into the recurrent states
    // hot experts (a dev1 layer): n_hot experts copied to dev0 (same row layout as gate_e/up_e/down_e);
    // hmap0/hmap1: expert id -> hot slot or -1, on dev0 / dev1
    DT hot_g, hot_u, hot_d;
    int n_hot = 0;
    const int *hmap0 = nullptr, *hmap1 = nullptr;
};

}  // namespace

static int g_bpf_rate = 0;    // look-ahead prefetch pace (see g_bpf below)
static int g_bpf_blocks = 4, g_bpf_blocks_v = 1;  // look-ahead prefetch: one-warp blocks issuing a list, plain steps /
                                                // verify passes (WHIZZFER_BPF_BLOCKS=plain[,verify])

struct Engine::Impl {
    EngineConfig cfg;
    std::unique_ptr<GgufFile> trunk, engram;
    const GgufTensor* tok_embd = nullptr;
    const GgufTensor* ple_tab = nullptr;
    const uint8_t* ple_data = nullptr;   // resident copy of the n-gram table
    const uint8_t* tok_data = nullptr;   // resident copy of the token embedding
    float eps = 1e-6f, rope_base = 1e7f;
    int n_rot = 64, ple_layer = 1, n_layer = 40;
    int64_t ple_eos = 248044;
    uint64_t ple_mult[3] = {};
    int64_t ple_off[16] = {}, ple_voc[16] = {};
    int n_vocab = 248320;
    std::vector<Layer> L;
    DT out_hc_norm, out_hc_down, out_hc_up, output;
    size_t bytes_dev[2] = {0, 0};

    // ---- device buffers (dev0)
    float *res, *mixed, *lo, *rstd, *qkvz, *o, *qkv, *qatt, *att, *pm, *pl, *po, *rlog, *h, *ext, *pkey, *pval, *pst;
    float *logits, *in_dev;  // in_dev: [embed 2048 | ple_emb 2048]
    int* pos_dev;
    unsigned int* ticket;
    unsigned long long* best;
    MoeRoute* route;
    int8_t* xq; float *xd, *xs;
    float *gdn_S, *gdn_ring, *ple_ring;
    int* gdn_pcnt = nullptr;  // k_gdn_pf's per-head arrival counters (32, zero between launches)
    int* gdn_pend = nullptr;  // deferred commit: accepted drafts of the last verify pass not yet in the states
    int gdn_pend_host = 0;
    bool gdncd_on() const;
    void gdn_flush();
    void *kc, *vc;                             // attention cache: __half, or int8 (cfg.kv8) with scales kcs/vcs
    __half *kcs = nullptr, *vcs = nullptr;
    __half* idx_raw; void* idx_pool;           // pooled indexer keys: float, or __half (cfg.pool16)
    float *qi_raw, *ki_raw, *qi, *qsa_scores; int *qsa_sel, *qsa_nsel;
    // ---- dev1 buffers
    int8_t* xq1; float *xd1, *xs1, *h1, *part1; MoeRoute* route1;
    // ---- pinned host
    float* in_host;     // [embed | ple_emb]
    int* pos_host;
    unsigned long long* best_host;
    uint8_t* xch;       // exchange: xq 2048 | xd 64 f | xs 64 f | route
    float* xch_part;    // 2048
    // ---- v2 buffers
    float *part, *lo_f;          // [8][260] hc down partials, final lo/inject
    Q8 mixed_q, o_q, att_q, h_q; // dev0 quantized activations
    Q8 x1_q, h1_q;               // dev1
    unsigned int *step_dev0, *step_dev1, *step_host, *xerr;
    XchSlot* slots = nullptr;    // mapped host memory, one per offloaded layer
    std::vector<int> slot_of;    // layer -> slot index
    cudaGraphExec_t graph1 = nullptr;
    unsigned int step_counter = 0;
    int n_remote = 0;
    bool has_dev1 = false;
    int max_slots = 1;
    struct SlotState {
        int pos = 0;
        int cur_tok = -1;
        std::vector<int> hist;
        float temp = 0.f;
        float top_p = 1.f;
        int top_k = 0;
        unsigned long long seed = 42ull;
    };
    std::vector<SlotState> slot_st;
    bool mtp_slot0_synced = false;
    int mtp_slot0_pos = 0;
    Q4BatchParams* d_bp = nullptr;
    Q4BatchParams* h_bp = nullptr;
    float* batch_logits = nullptr;
    unsigned long long* batch_best = nullptr;
    unsigned long long* batch_best_host = nullptr;
    SampPar* batch_samp_dev = nullptr;
    int* batch_samp_pos = nullptr;
    size_t trk_dense = 0, trk_mtp_dense = 0, trk_mtp_exp = 0, trk_exp = 0;  // byte model of a pass (xstat_read)
    cudaStream_t s0 = nullptr, s1 = nullptr;
    cudaEvent_t ev_to1 = nullptr, ev_to0 = nullptr;
    cudaGraphExec_t graph = nullptr;
    int pos = 0;
    // images: rope positions per cache slot (M-RoPE: an image's tokens share t and spread over rows h and columns w,
    // and the text after it continues at t + max(rows, cols)); kernels read them through g_mrope once set
    int4* mrope_dev = nullptr;   // [max_ctx + MROPE_PAD] (t, h, w, 0), allocated with the first image
    std::vector<int4> mrope_host;
    bool mrope_on = false;       // g_mrope points at mrope_dev (else the slot is the position)
    int rope_off = 0;            // rope position - slot for the next text token
    static constexpr int MROPE_PAD = 64;
    std::unique_ptr<VisionEncoder> vis;
    void set_mrope(bool on);
    int n_attn = 0, n_gdn = 0;
    std::vector<int> hist;  // tokens so far (for the n-gram hash)
    // prefix-cache checkpoints along the currently resident KV lineage (sorted by ascending pos)
    struct Ckpt {
        int id = 0;
        int pos = 0;
        int rope_off = 0;
        bool mrope_on = false;
        std::vector<int> hist;
        std::vector<uint8_t> buf;  // packed [gdn_S | gdn_ring | ple_ring | mtp_hprev]
    };
    std::vector<Ckpt> ckpts;
    int ckpt_next_id = 1;
    // parked sessions: full per-conversation state (recurrent rings + attention KV/indexer + MTP rows [0, pos)) in host RAM
    struct Session {
        int id = 0;
        int pos = 0;
        int rope_off = 0;
        bool mrope_on = false;
        std::vector<int> hist;
        std::vector<int4> mrope;
        std::vector<uint8_t> buf;
        std::vector<Ckpt> ckpts;
    };
    std::vector<Session> sessions;
    int sess_next_id = 1;
    static constexpr int QSA_SCORE_TILE = 128;
    size_t state_bytes_for(int npos) const {
        const size_t sz_s = (size_t)n_gdn * 32 * 128 * 128 * 4;
        const size_t sz_r = (size_t)n_gdn * 4 * 8192 * 4;
        const size_t sz_p = (size_t)16 * HCD * 4;
        const size_t sz_m = mtp_on ? (size_t)HCD * 4 : 0;
        if (npos <= 0) return 0;
        const size_t e_kv = cfg.kv8 ? 1 : 2;
        const size_t e_pool = cfg.pool16 ? 2 : 4;
        const size_t n_pool = (size_t)(npos + 3) / 4;
        const size_t w_kv = (size_t)npos * 512 * e_kv;
        const size_t w_sc = cfg.kv8 ? (size_t)npos * 16 * 2 : 0;
        const size_t w_ir_tail = (size_t)4 * 128 * 2;  // 4-slot tail block for incomplete QSA pool block
        const size_t w_ip = n_pool * 128 * e_pool;
        size_t total = sz_s + sz_r + sz_p + sz_m;
        total += (size_t)n_attn * (2 * w_kv + 2 * w_sc + w_ir_tail + w_ip);
        if (mtp_on) total += 2 * w_kv + 2 * w_sc + w_ir_tail + w_ip;
        return total;
    }
    bool dump = false;
    std::vector<float> dumpbuf;
    int dbg_layer = -1;  // when dumping, also tap the intermediates of this layer
    std::vector<std::pair<std::string, std::vector<float>>> taps;
    void tap(const char* name, const void* dptr, int n, bool is_int = false) {
        if (!dump || dbg_layer < 0) return;
        CK(cudaStreamSynchronize(s0));
        if (s1) CK(cudaStreamSynchronize(s1));
        std::vector<float> v(n);
        if (is_int) {
            std::vector<int> iv(n);
            CK(cudaMemcpy(iv.data(), dptr, n * 4, cudaMemcpyDeviceToHost));
            for (int i = 0; i < n; ++i) v[i] = (float)iv[i];
        } else {
            CK(cudaMemcpy(v.data(), dptr, n * 4, cudaMemcpyDeviceToHost));
        }
        taps.push_back({name, std::move(v)});
    }
    // verify-path tap (token 0): syncs s0 only, since dev1's stream waits on s0's next layer in flags mode
    void tap_v(const char* name, const void* dptr, int n, bool is_int = false) {
        if (!dump || dbg_layer < 0) return;
        CK(cudaStreamSynchronize(s0));
        std::vector<float> v(n);
        if (is_int) {
            std::vector<int> iv(n);
            CK(cudaMemcpy(iv.data(), dptr, n * 4, cudaMemcpyDeviceToHost));
            for (int i = 0; i < n; ++i) v[i] = (float)iv[i];
        } else {
            CK(cudaMemcpy(v.data(), dptr, n * 4, cudaMemcpyDeviceToHost));
        }
        taps.push_back({name, std::move(v)});
    }
    // profiling (non-graph mode): events after each launch, attributed to labels
    bool prof = false;
    std::vector<std::pair<const char*, cudaEvent_t>> marks;
    std::vector<cudaEvent_t> evpool;
    std::map<std::string, double> prof_ms;
    int prof_steps = 0;
    void mark(const char* label) {
        if (!prof) return;
        if (marks.size() >= evpool.size()) { cudaEvent_t e; CK(cudaEventCreate(&e)); evpool.push_back(e); }
        cudaEvent_t e = evpool[marks.size()];
        cudaStreamCaptureStatus cs;
        CK(cudaStreamIsCapturing(s0, &cs));
        if (cs == cudaStreamCaptureStatusActive) CK(cudaEventRecordWithFlags(e, s0, cudaEventRecordExternal));
        else CK(cudaEventRecord(e, s0));
        marks.push_back({label, e});
    }
    void prof_collect() {
        for (size_t i = 1; i < marks.size(); ++i) {
            float ms; CK(cudaEventElapsedTime(&ms, marks[i - 1].second, marks[i].second));
            prof_ms[marks[i].first] += ms;
        }
        marks.clear();
        ++prof_steps;
    }

    explicit Impl(const EngineConfig& c);
    ~Impl();
    DT upload(const std::string& name, int dev, bool to_f32 = false);
    void alloc_buffers();
    void enqueue(bool dump_layers);
    void prepare_inputs(int token);
    void layer_moe(int il);
    void remote_moe(int il);
    void enqueue_dev1();
    void bench_kernels();
    // ---- chunked prefill
    struct PB {
        float *emb, *ple, *res, *rstd, *part, *lo, *mixed, *qkvz, *conv, *qn, *kn, *gb, *o, *qkv, *qatt, *att, *rlog, *wts,
            *sg, *hp, *yp, *hsh, *ysh, *ext, *pkey, *pval, *pst, *nrm;
        int *ids, *counts, *offs, *fill, *list, *ilist, *icount, *ioffs;
        Q8B mq, oq, aq, hq, hshq;
        float *qib_raw, *kib_raw, *qib, *scores; int *sel, *nsel;
        float *gu, *gush, *gu1;  // [pairs][1024] gate|up
        Q8B xnq, loq; float *lo_raw, *hgate;
        int *work, *nwork, *work1, *nwork1;
        // dev1
        Q8B x1; int *ids1, *counts1, *offs1, *fill1, *list1; float *wts1, *hp1, *yp1, *part1; Q8B hq1;
        // pinned host
        float* in_host;   // [T][embed 2048 | ple 2048]
        uint8_t* xh;      // x quantized + ids + wts for dev1
        float* parth;     // [T][2048]
    } pb;
    bool pb_ready = false;
    int pb_T = 0;  // tokens per chunk the prefill buffers hold (cfg.prefill_chunk, at most TMAX)
    bool qsa_on = getenv("WHIZZFER_DENSE") == nullptr;
    bool use_mmq = getenv("WHIZZFER_DP4A") == nullptr;
    bool all_logits = false;
    std::vector<float> all_logits_buf;
    void alloc_prefill();
    // emb/emb_row (optional): token t's input embedding is emb[emb_row[t] * NE ..] when emb_row[t] >= 0 (images)
    int prefill_chunk(const int* toks, int T, const float* emb = nullptr, const int* emb_row = nullptr);
    int prefill_chunk_slot(int slot, const int* toks, int T, bool compute_logits = true, bool claim_mtp = true,
                           const float* emb = nullptr, const int* emb_row = nullptr);
    int decode_batch_slots(const int* slot_ids, int B, int* out_toks);
    // ---- attention cache / indexer pool access and launches for either element type (cfg.kv8, cfg.pool16)
    struct KvL { void* k; void* v; __half* ks; __half* vs; };
    KvL kv_at_slot(int slot, int attn_idx) const {
        const size_t lay = (size_t)slot * n_attn + attn_idx;
        const size_t e = lay * cfg.max_ctx * 512, sc = lay * cfg.max_ctx * 16;
        if (cfg.kv8) return {(int8_t*)kc + e, (int8_t*)vc + e, kcs + sc, vcs + sc};
        return {(__half*)kc + e, (__half*)vc + e, nullptr, nullptr};
    }
    KvL kv_at(int attn_idx) const { return kv_at_slot(0, attn_idx); }
    KvL kv_mtp() const { return {kc_m, vc_m, kcs_m, vcs_m}; }
    void* pool_at_slot(int slot, int attn_idx) const {
        const size_t lay = (size_t)slot * n_attn + attn_idx;
        return (uint8_t*)idx_pool + lay * (cfg.max_ctx / 4 + 1) * 128 * (cfg.pool16 ? 2 : 4);
    }
    void* pool_at(int attn_idx) const { return pool_at_slot(0, attn_idx); }
    __half* idx_raw_at(int slot, int attn_idx) const {
        return idx_raw + ((size_t)slot * n_attn + attn_idx) * IDX_RAW_RING * 128;
    }
    float* gdn_S_at(int slot, int gdn_idx) const {
        return gdn_S + ((size_t)slot * n_gdn + gdn_idx) * 32 * 128 * 128;
    }
    float* gdn_ring_at(int slot, int gdn_idx) const {
        return gdn_ring + ((size_t)slot * n_gdn + gdn_idx) * 4 * 8192;
    }
    float* ple_ring_at(int slot) const {
        return ple_ring + (size_t)slot * 16 * HCD;
    }
    void l_qk_prep(dim3 grid, const float* qg, const Layer& y, float* qout, const KvL& c, const int* pos_p);
    void l_attn_sel(dim3 grid, const float* q, const KvL& c, const int* pos_p, const int* sel, const int* nsel,
                    float* pm, float* pl, float* po);
    void l_qk_prep_b(int T, const float* qkv, const Layer& y, float* qout, const KvL& c, int pos0);
    void l_attn_prefill(int T, bool v2, const float* q, const KvL& c, const float* qkv, int pos0, const int* sel,
                        const int* nsel, float* att);
    void l_idx_prep(dim3 grid, const float* qraw, const float* kraw, const Layer& y, const int* pos_p, __half* raw,
                    void* pool, float* qout, bool do_pool = true);
    void l_idx_pool_v(int NT, const float* kraw, const Layer& y, const int* pos_p, const __half* raw, void* pool);
    void l_idx_pool_b(int nblk, const __half* raw, const Layer& y, int b_first, void* pool);
    void l_qsa_score(dim3 grid, const float* q, const void* pool, const int* pos_p, float* scores, int ld = 0);
    void l_qsa_score_b(dim3 grid, const float* q, const void* pool, int pos0, int ld, float* scores);
    void selftest(int T);
    void bench_moe(int T);
    bool use_flags_now = false;
    bool last_graphs = false;
    // WHIZZFER_HOSTGAP: time each step's / pass's main-GPU graph (the host's share of a step = wall - this)
    bool hg_on = getenv("WHIZZFER_HOSTGAP") != nullptr;
    cudaEvent_t hg_ev[2] = {nullptr, nullptr};
    double hg_gpu = 0;
    void hg_add() {
        if (!hg_on) return;
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, hg_ev[0], hg_ev[1]));
        hg_gpu += ms * 1e-3;
    }
    bool graph_prof_built = false;
    std::vector<std::pair<const char*, cudaEvent_t>> graph_marks;
    // verify-pass profile: graphs rebuilt with event nodes, times per token count ("v<NT> label")
    bool gvp_built[NTV + 1] = {};
    std::vector<std::pair<const char*, cudaEvent_t>> gv_marks[NTV + 1];
    std::map<int, int> prof_vn;
    std::set<std::string> labs;
    const char* vlab(int NT, const char* l) { return labs.insert("v" + std::to_string(NT) + " " + l).first->c_str(); }

    // ---- MTP head (blk.40) and speculative decoding
    bool mtp_on = false;
    Layer M;
    DT m_eh, m_enorm, m_hnorm, m_hhn, m_hhd, m_hhu;
    int draft_vocab = 0;
    DT dhead;                                  // Q4_0 copy of the LM head's first draft_vocab rows (g_dhead)
    uint32_t* dsk_bits = nullptr;              // sketched draft head (g_dsketch): sign bits of the draft rows
    float* dsk_scale = nullptr;                // their mean |w|
    float* dsk_coarse = nullptr;               // a draft row's coarse logits
    unsigned int* dsk_max = nullptr;           // their maximum (f2key)
    int dsk_grid = 0;
    const int* dsk_map = nullptr;              // the draft rows' sketch rows when the sketch holds every row (lsk_bits)
    // the greedy LM head from the sketch (g_lsk): every row's sign bits / mean |w| in token order
    uint32_t* lsk_bits = nullptr;
    float* lsk_scale = nullptr;
    bool lsk_on = false;                       // g_lsk > 0 and the sketch was made
    unsigned int* lsk_max = nullptr;           // per token: the coarse maximum (f2key)
    float* lsk_scr = nullptr;                  // probe (WHIZZFER_LMSK=probe): NTV x n_vocab coarse logits
    unsigned long long* lsk_best = nullptr;    // probe: the sketched head's argmax keys
    unsigned long long* lsk_st = nullptr;      // probe statistics (k_lsk_stats)
    bool lsk_ok() const { return lsk_on && !samp_on; }  // greedy graphs only: sampling keeps the exact head
    void lsk_coarse(int NT, const Q8& in, float* lg);
    void lsk_fix(int NT, const Q8& in, float* lg, float delta, unsigned long long* bst);
    void lsk_probe(int NT, const Q8& in, const unsigned long long* bst);
    int* dmap = nullptr;                       // cfg.draft_ids: draft row j scores token dmap[j] (else token j)
    const uint8_t* tok_map = nullptr;          // token embedding, host memory mapped for the device
    void *kc_m = nullptr, *vc_m = nullptr;     // the MTP head's cache, same types as kc/vc and idx_pool
    __half *kcs_m = nullptr, *vcs_m = nullptr, *raw_m = nullptr;
    void* pool_m = nullptr;
    float *mtp_h = nullptr, *mtp_hprev = nullptr, *res_m = nullptr;
    Q8B mq4{};
    Q8B mq_v{};  // MTP rows of a verify pass, 4 a row (k_mtp_prep_v)
    float* res_mv = nullptr;
    int *cpos = nullptr, *dpos = nullptr, *drafts_dev = nullptr, *io_dev = nullptr, *tok_dev = nullptr;
    unsigned long long* best_m = nullptr;
    // sampling (kernels_sample.cuh): parameters on the device; candidate scratch for NTV rows (allocated when first on)
    bool samp_on = false;
    SampPar samp_host{1.f, 1.f, 0, 0, 0ull};
    SampPar* samp_dev = nullptr;
    unsigned long long *samp_cand = nullptr, *samp_z = nullptr;
    int* samp_cnt = nullptr;
    float* samp_conf = nullptr;  // [NTV] the draft rows' sampled-token probabilities (their confidence)
    int* samp_pos = nullptr;     // prefill: position before the sampled token
    // the other mode's graphs (greedy and sampling passes differ): swapped in when the mode changes
    cudaGraphExec_t alt_graph = nullptr, alt_graph1 = nullptr, alt_gv[NTV + 1] = {}, alt_gv1[NTV + 1] = {};
    void alloc_samp();
    void swap_graphs();
    // sample rows of logits (n per row) whose argmax keys are in best (written back: low half = the sampled token).
    // Row y's token sits at position pos_p[0] + pos_add + y * pos_row. conf: kept-set probability per row (or null)
    void sample_rows(const float* lg, int n, unsigned long long* best, int rows, const int* pos_p, int pos_add,
                     int pos_row, float* conf, const int* vmap = nullptr);
    int samp_test(int N);
    // verify buffers, dev0 (NTV tokens)
    float *in_dev_v, *res_v, *mixed_v, *part_v, *rstd_v, *lo_fv, *qkvz_v, *kvs_v, *o_v, *qkv_v, *qatt_v, *qi_raw_v,
        *ki_raw_v, *qi_v, *scores_v, *pm_v, *pl_v, *po_v, *rlog_v, *ext_v, *pkey_v, *pval_v, *pst_v, *logits_v;
    int *sel_v, *nsel_v, *toks_v;
    unsigned int* ticket_v;
    MoeRoute* route_v;
    unsigned long long* best_v;
    Q8 mixed_qv{}, o_qv{}, att_qv{}, h_qv{};
    // dev1
    Q8 x1v{}, h1v{};
    MoeRoute* route1v = nullptr;
    float* part1v = nullptr;
    XchSlotV* slots_v = nullptr;
    // LM head on both cards (g_lms): rows [0, lms_r0) here, [lms_r0, n_vocab) on dev1
    int lms_r0 = 0;                    // 0: off
    bool lms_now = false;              // the current mode's graphs use it (greedy, or sampling with 0 < top_k <= LMS_K)
    uint8_t* lms_w = nullptr;          // dev1: its rows of the LM head
    float* lms_lg = nullptr;           // dev1: NTV x its rows
    unsigned int* lms_cnt = nullptr;   // dev1: blocks done (k_lms_topk)
    Q8 lms_x{};                        // dev1: NTV tokens
    MoeRoute* lms_route = nullptr;     // dev1: scratch (k_xrecv_v copies routes)
    XchSlotV* lms_slot = nullptr;      // mapped host
    static constexpr int LMS_IL = 62;  // exchange sequence slot (layers use 0 .. n_layer - 1)
    void setup_lms();
    bool lms_ok() const { return lms_r0 > 0 && lms_now; }
    Segs lms_seg1() const { Segs s; s.n = 1; s.s[0] = {lms_w, n_vocab - lms_r0, output.row_bytes, 0}; return s; }
    Segs lms_seg0() const { Segs s; s.n = 1; s.s[0] = {output.d, lms_r0, output.row_bytes, 0}; return s; }
    // pinned host
    float* in_host_v = nullptr;
    int *toks_host = nullptr, *io_host = nullptr, *tokin_host = nullptr;
    cudaGraphExec_t gv[NTV + 1] = {}, gv1[NTV + 1] = {};
    // speculative state
    int spec_next = -1;
    std::vector<int> spec_drafts;
    bool spec_need0 = true;      // the MTP entry of the pending token's position is not written yet
    bool spec_rand = false;
    unsigned long long rng = 88172645463325252ull;
    long long spec_drafted = 0, spec_accepted = 0;
    long long spec_hist[NTV + 1][NTV] = {};  // passes by tokens verified (1..NTV) and drafts accepted (0..NTV-1)
    FILE* spec_dump = nullptr;   // WHIZZFER_SPEC_DUMP: per pass "NT a conf..." (the drafts' chain confidences)
    float dump_conf[NTV] = {};
    // confidence-based draft length
    float* conf_part = nullptr;  // [SUMEXP_BLOCKS] softmax partial sums of the current draft row
    float* conf_par = nullptr;   // [0]: p_draft (device, read by k_conf)
    bool conf_on() const { return cfg.spec_p_draft > 0.f || cfg.spec_p_verify > 0.f; }  // confidence kernels in the pass
    bool cond_on() const { return cfg.spec_cond && cfg.spec_k > 1 && cfg.spec_p_draft > 0.f; }  // rows skipped in graphs
    cudaStream_t sb = nullptr;   // capture stream of the conditional draft rows' bodies
    bool capturing_v = false;    // enqueue_v is being captured into a graph
    long long spec_passes = 0, spec_verified = 0, spec_rows = 0;
    void draft_row_conf(int j, cudaGraphConditionalHandle h, bool use_h);
    int take_drafts();           // after a verify pass: drafts to verify next (spec_drafts), returns their count
    // routing statistics
    int* rstat = nullptr;        // [40][256] counts (dev0)
    bool rstat_on = false;
    // routing dump: chunked prefill appends every token's 8 routed experts per layer (bench/basalt/simulate.py)
    bool rdump_on = false;
    std::vector<std::vector<int>> rdump;  // [layer][token * 8]
    // timing ablation: routes of decode steps / verify passes recorded (rtab_mode 1, WHIZZFER_ROUTE_REC = file, written
    // at exit) or replayed after the router (2, WHIZZFER_ROUTE_PLAY = file); rtab[pos * n_layer + il], RTAB_NPOS positions
    static constexpr int RTAB_NPOS = 4096;
    MoeRoute* rtab = nullptr;
    int rtab_mode = 0;
    std::string rtab_path;
    void route_tab(MoeRoute* r, int NT, int il) {
        if (rtab_mode) k_route_tab<<<1, 256, 0, s0>>>(r, NT, pos_dev, il, n_layer, RTAB_NPOS, rtab, rtab_mode == 2);
    }
    void init_rtab();
    void drop_graphs();
    // MoE through the dedup kernels (kernels_moe.cuh); hot_w: the layer's hot copies (dev0) instead of its experts
    void gu_d(cudaStream_t st, const Layer& y, bool hot_w, const MoeRoute* route, int NT, int mode, const int* hmap,
              int side, const Q8& x, const Q8& h);
    void dn_d(cudaStream_t st, const Layer& y, bool hot_w, const MoeRoute* route, int NT, int mode, const int* hmap,
              int side, const Q8& h, const float* ext, float* res, const float* inject, float* part);
    void load_hot();
    std::vector<std::vector<int>> hot_ids;  // per layer: the experts with copies on dev0 (hot slot order)
    int moe_test();
    void load_mtp();
    void make_dhead();
    void make_dsketch();
    // L2 prefetch lists (g_pf_mb): pf_next[il] = the weights after layer il (experts on dev1) in their order of use
    std::vector<PfList> pf_next, pf_next_v;  // per offloaded layer: what to prefetch in decode steps / verify passes
    unsigned int* pf_sink = nullptr;
    int pf_grid = 0;
    void build_pf();
    void build_bpf();
    // look-ahead prefetch (g_bpf): per layer, A at the layer's start (attention / GDN input weights), B after them
    // (output projection, MoE-side hc, router, shared expert), C at the MoE (the next layer's hc mixing)
    std::vector<PfList> bpf_a, bpf_b, bpf_c;
    cudaStream_t spf = nullptr;
    cudaEvent_t ev_pf = nullptr, ev_pfj = nullptr;
    bool bpf_used = false;
    int bpf_nb = 1;  // blocks of the look-ahead prefetch kernels being enqueued (g_bpf_blocks / g_bpf_blocks_v)
    void bpf(const std::vector<PfList>& v, int il) {  // fork: prefetch while s0 goes on
        if (il < 0 || il >= (int)v.size() || !v[il].cnt) return;
        CK(cudaEventRecord(ev_pf, s0));
        CK(cudaStreamWaitEvent(spf, ev_pf, 0));
        k_l2_bulk<<<bpf_nb, 32, 0, spf>>>(v[il], (unsigned int)g_bpf_rate);
        bpf_used = true;
    }
    void bpf_join() {
        if (!bpf_used) return;
        CK(cudaEventRecord(ev_pfj, spf));
        CK(cudaStreamWaitEvent(s0, ev_pfj, 0));
        bpf_used = false;
    }
    void l2_touch(int il, bool verify = false) {
        const std::vector<PfList>& pl = verify ? pf_next_v : pf_next;
        if (il < (int)pl.size() && pl[il].cnt) k_l2_touch<<<pf_grid, 256, 0, s0>>>(pl[il], pf_sink);
    }
    void alloc_spec();
    void prepare_row(int token, int64_t p1, int64_t p2, float* dst);
    void enqueue_v(int NT);
    void enqueue_v_dev1(int NT);
    void layer_moe_v(int il, int NT);
    void mtp_kv_row(const int* tok_p, const float* h, const int* pos_p);
    struct MkBuf { float *part, *rstd, *lo, *mixed, *qkv, *ki; Q8 mq; };
    MkBuf mkb{};             // the side stream's buffers (g_mtpkvb 2)
    int* pos_k = nullptr;    // its rows' positions
    cudaStream_t smk = nullptr;
    cudaEvent_t ev_mk = nullptr, ev_mkj = nullptr;
    bool mk_pending = false;
    void mtp_prep_v(int R, cudaStream_t st, const int* toks, const float* res, const int* pos0_p, const int* pos_p,
                    int* pos_out);
    void mtp_kv_v(int R, cudaStream_t st, const MkBuf& b, const int* pos_arr);
    void mk_fork() { CK(cudaEventRecord(ev_mk, s0)); CK(cudaStreamWaitEvent(smk, ev_mk, 0)); }
    void mk_end() { CK(cudaEventRecord(ev_mkj, smk)); mk_pending = true; }
    void mk_join() {
        if (!mk_pending) return;
        CK(cudaStreamWaitEvent(s0, ev_mkj, 0));
        mk_pending = false;
    }
    void mtp_draft_row(int j, int parts = 3);  // parts (bench): 1 the MTP layer, 2 the head and the draft, 3 both
    int run_verify(const int* toks, int NT);
};

static void* dmalloc(size_t n) { void* p; CK(cudaMalloc(&p, n)); CK(cudaMemset(p, 0, n)); return p; }

// Kernel launch options, set in the constructor from the main GPU (the hc kernels only run there):
// g_hcpf  hc mixing with weight tiles fetched first (k_hc_down_pf / k_hc_up2_pf); WHIZZFER_HCPF=0 turns it off
// g_pdl   programmatic dependent launch for kernels that call pdl_wait (sm_90+); WHIZZFER_PDL=0 turns it off
// g_router16  router weights stored as BF16 when their F32 values are exactly BF16 (bit-identical, half the bytes);
//             WHIZZFER_ROUTER16=0 keeps F32
// g_hcpfv  hc mixing of verify passes (2..8 tokens) with one weight-tile read per pass (k_hc_down_pfv / k_hc_up2_pfv,
//          bit-identical per token); WHIZZFER_HCPFV=0 turns it off
// g_dhead  the MTP draft rows use a Q4_0 copy of the LM head's draft-vocabulary rows (drafts only: verification uses
//          the real head, so the output is unchanged); WHIZZFER_DHEAD=0 uses the Q6_K head
// g_gdnv2  verify passes' gated DeltaNet with the per-token conv / norms / gates done before the state recurrence
//          (k_gdn_v2, bit-identical); WHIZZFER_GDNV2=0 uses k_gdn_v
// g_pf_mb  while waiting for the second GPU's experts, read up to this many MB of the next layer's weights into the main
//          GPU's L2 (k_l2_touch; loads only, same arithmetic); WHIZZFER_PF_MB=0 turns it off
// g_pf_mb_v  the same in verify passes, whose second-GPU wait is longer (WHIZZFER_PF_MB_V): the whole next layer
// d_tok_fast (device flag)  the per-token expert kernels of multi-token passes run their blocks token-fastest, so
//          repeated experts come from the L2 (same work per block); WHIZZFER_TOKFAST=0 keeps the grid order
static bool g_hcpf = true, g_pdl = false, g_router16 = true, g_dhead = true, g_hcpfv = true, g_gdnv2 = true;
// g_gdnv3  verify passes' gated DeltaNet by k_gdn_v3 (one thread a state column: no block syncs in the recurrence;
//          bit-identical to k_gdn_v2); WHIZZFER_GDNV3=0 uses k_gdn_v2
static bool g_gdnv3 = false;
// g_gdncd  deferred GDN commit (with g_gdnv3): the accept stage only writes the accepted drafts' conv inputs
//          (k_gdn_ring_commit); their state updates run in the next verify pass's k_gdn_v3 as it loads the state
//          (saves k_gdn_commit's read and write of every state), or in a flush before a plain step or a prompt.
//          Bit-identical. WHIZZFER_GDNCD=0 runs k_gdn_commit in the accept stage
static bool g_gdncd = false;
// g_hcpfw  the verify passes' hc mixing kernels unpack each weight item once and dot it with every token
//          (k_hc_down_pfw / k_hc_up2_pfw, bit-identical to the _pfv kernels); WHIZZFER_HCPFW=0 turns it off
static bool g_hcpfw = true;
// g_hcpfb  the _pfw kernels with their per-token warp reductions batched over the tokens (k_hc_down_pfb /
//          k_hc_up2_pfb, bit-identical): bit 1 verify passes, bit 2 single-token mixes (in place of k_hc_down_pf /
//          k_hc_up2_pf: the same operations per value); WHIZZFER_HCPFB=0..3
static int g_hcpfb = 3;
// g_xwf    offloaded layers: the shared expert's down projection runs before the wait for the second card (its sums
//          into ext) and k_xwait_add adds the reply and both into res (k_moe_down2's arithmetic), so one small kernel
//          follows the reply instead of the wait's copy and the down kernel. Bit-identical. WHIZZFER_XWF: bit 1 verify
//          passes, bit 2 plain steps (slower there: the plain step's wait is shorter than the down kernel), 0 = off
static int g_xwf = 1;
// g_gdnpf  k_gdn_post fused into the GDN kernel: bit 1 verify passes (inside k_gdn_v3), bit 2 plain steps (k_gdn_pf:
//          the last of a head's blocks runs it). Bit-identical. WHIZZFER_GDNPF=0..3
static int g_gdnpf = 0;
// g_mtpkvb  MTP cache entries: 0 one mtp_kv_row call a row on s0; 1 verify passes in one batch of NT rows after the
//          acceptance (mtp_prep_v / mtp_kv_v, the same values); 2 the batch on a side stream (smk), forked when the
//          pass's last layer is done and joined before the acceptance (it runs beside the head mix and the LM head),
//          and the plain step's row forked at the step's start (joined at its end); 3 verify passes as 1, plain steps
//          as 2. WHIZZFER_MTPKVB=0..3
static int g_mtpkvb = 3;
// g_lms    the LM head on both cards: rows 0 .. g_lms - 1 on the main card, the rest on the second at the same time (its
//          top LMS_K keys a token come back; see k_lms_topk). 0 = off. WHIZZFER_LMS=rows
static int g_lms = 0;
// g_dsketch  draft rows score the draft vocabulary with a 1-bit sketch of its LM-head rows (33 MB against 217 MB of
//          Q6_K) and compute exact logits only for rows within g_dsk_delta of the sketch's maximum (k_sketch_coarse,
//          k_sketch_fix); drafts only, the output is unchanged. WHIZZFER_DSKETCH=0 turns it off,
//          WHIZZFER_DSKETCH_DELTA sets the band (logit units)
static bool g_dsketch = true;
static float g_dsk_delta = 6.f;
// g_lsk    the greedy LM head from a 1-bit sketch of every row (k_sketch_coarse_n; 65 MB, which the draft rows then also
//          read, through the draft map) with exact logits for the rows within g_lsk of the coarse maximum
//          (k_sketch_fix_n, the head's arithmetic) and the argmax over those rows only. NOT exact: the output changes
//          where the exact argmax falls outside them (quality gate). Sampling keeps the exact head.
//          WHIZZFER_LMSK=delta (0: off); WHIZZFER_LMSK=probe keeps the exact head and counts what the sketch would do
//          (Engine::lsk_report), WHIZZFER_LMSK_PD its delta (default 8)
static float g_lsk = 0.f, g_lsk_pd = 8.f;
static bool g_lsk_probe = false;
// g_moewi  multi-token dedup gate/up (k_moe_gu_dw): each weight item unpacked once and dotted with every token that
//          uses the expert, and the dedup down kernel likewise (k_moe_dn_dw); bit-identical to k_moe_gu_d / k_moe_dn_d;
//          WHIZZFER_MOEWI=1 turns it on
static bool g_moewi = false;
// g_hcg   verify passes' hc mixing in token groups (WHIZZFER_HCG = 2 or 4): grid z = groups, each block runs g_hcg
//         tokens with the _pfw kernels (per token the same work; a short last group computes unused token rows, all
//         inside the NTV-token buffers). 0 = all tokens in one block.
// g_dn1   verify passes on the 3070 with --dedup3: the dedup down kernel (dn_d: each expert's rows read once for all
//         its tokens; bit-identical) in place of the per-token down kernel (WHIZZFER_DN1=1)
// g_dd0   verify passes on the 5070 Ti with --dedup3: the dedup gate/up and down kernels (as --dedup) in place of the
//         per-token ones (WHIZZFER_DD0=1)
static int g_hcg = 0;
static bool g_dn1 = false, g_dd0 = false;
// g_skip  timing ablation only (wrong output): parts left out of every step and verify pass, WHIZZFER_SKIP = comma list
//         of hc, gdn_in, gdn_core, gdn_out, attn_in, attn_core, attn_out, router, moe (5070 Ti layers' experts and the
//         second card's layers' shared expert stay), lm_head, ple, remote (the second card's experts: send, wait and
//         its graph; the shared expert stays), mtp_kv (MTP cache rows), drafts (MTP draft rows), head (the output mixing).
//         With WHIZZFER_ROUTE_PLAY every pass uses the routes recorded by WHIZZFER_ROUTE_REC (k_route_tab), so no
//         skipped part changes which experts a pass reads ("router" then removes only the router's own work).
enum { SK_HC, SK_GDN_IN, SK_GDN_CORE, SK_GDN_OUT, SK_ATTN_IN, SK_ATTN_CORE, SK_ATTN_OUT, SK_ROUTER, SK_MOE, SK_LM_HEAD,
       SK_PLE, SK_REMOTE, SK_MTPKV, SK_DRAFTS, SK_HEAD, SK_N };
static unsigned g_skip = 0;
static bool skp(int b) { return (g_skip >> b) & 1u; }
// g_gemv_rw   rows a warp of the decode GEMVs with K >= 1024 (k_gemvq_rw for 4 / 8, k_gemvq for 2; all bit-identical);
//             0 = by the row count: 8 for g_gemv_rw8_lo..g_gemv_rw8_hi rows (gdn_in 12352, attn_in 9216), else 2.
//             WHIZZFER_GEMV_RW, WHIZZFER_GEMV_RW8 (lo,hi)
// g_gemv_rwv  the same for the verify passes' GEMVs (k_gemvq_v); WHIZZFER_GEMV_RWV. 0 = as decode, except: Q8R
//             weights (cheap items) at >= g_gemv_rwv_nt tokens take 2 (attn_in: RW8 loses from ~4 tokens), other
//             weights at >= g_gemv_rwv_nt4 tokens take 4 (gdn_in at 4 tokens: RW4 25.3 us, RW8 29.5, RW2 28.5), and
//             more than 65536 rows (the LM head) take 4. WHIZZFER_GEMV_RWV_NT (q8r[,other]).
//             g_gemv_rwv_max > 0: every verify GEMV of more than that many tokens takes 2 (WHIZZFER_GEMV_RWV_MAX).
static int g_gemv_rw = 0, g_gemv_rwv = 0, g_gemv_rw8_lo = 4096, g_gemv_rw8_hi = 16384, g_gemv_rwv_nt = 4;
static int g_gemv_rwv_nt4 = 4, g_gemv_rwv_max = 0;
// g_gemvx    verify GEMVs with K >= 1024 by k_gemvq_vx (input read once a warp item, conflict-free; bit-identical)
//            in place of k_gemvq_v, by shape: bit 1 the LM head (rows > 65536), bit 2 rows 4096 .. 65536 (gdn_in,
//            attn_in), bit 4 fewer rows (ssm_out, attn_out), from g_gemvx_nt0 to g_gemvx_nt1 tokens.
//            WHIZZFER_GEMVX=mask[,nt0[,nt1]]; default 2,4,8 (gdn_in / attn_in from 4 tokens: +0.4%, LOG 41)
static int g_gemvx = 2, g_gemvx_nt0 = 4, g_gemvx_nt1 = 8;
static bool gemvx_on(int rows, int NT) {
    const int cls = rows > 65536 ? 1 : rows >= 4096 ? 2 : 4;
    return (g_gemvx & cls) && NT >= g_gemvx_nt0 && NT <= g_gemvx_nt1;
}
static int gemv_rw_pick(int set, int rows) {
    return set ? set : rows >= g_gemv_rw8_lo && rows <= g_gemv_rw8_hi ? 8 : 2;
}
static int gemv_rwv_pick(int rows, int NT, bool q8r) {
    if (g_gemv_rwv) return g_gemv_rwv;
    if (g_gemv_rwv_max > 0 && NT > g_gemv_rwv_max) return 2;
    if (rows > 65536) return NT >= 2 ? 4 : 2;  // 1 token: as decode (RW4 520 vs 517 us)
    const int rw = gemv_rw_pick(0, rows);
    if (rw == 8 && q8r && NT >= g_gemv_rwv_nt) return 2;
    if (rw == 8 && !q8r && NT >= g_gemv_rwv_nt4) return 4;
    return rw;
}
static int g_pf_mb = 24, g_pf_mb_v = 48;
// g_bpf  look-ahead L2 prefetch in plain steps: the copy engine fetches the first g_bpf_mb MB of the next heavy
//        kernel's weights on a side stream while the kernels before it run (k_l2_bulk, sm_90+; loads only), at the
//        fork points of g_bpf_sel (1 layer start, 2 after the input projection, 4 at the MoE; 8 / 16 / 32: list 2
//        goes on with the FFN-side mixing, the router, the shared expert after its 4 MB head). WHIZZFER_BPF=0 turns
//        it off; WHIZZFER_BPF_MB / WHIZZFER_BPF_SEL. Whole kernels (32 MB) are slower: the copy engine's traffic
//        then delays the running kernel's own loads
// g_bpf_v  the same in verify passes (WHIZZFER_BPF_V=0 turns it off)
// g_bpf_rate  0: each list is queued at once; > 0: paced at that many GB/s (WHIZZFER_BPF_RATE)
static bool g_bpf = true, g_bpf_v = true;
static int g_bpf_mb = 4, g_bpf_sel = 63;

// launch with programmatic stream serialization (if pdl): the kernel may start before the previous one has finished
// and must call pdl_wait before reading its outputs
template <class... KArgs, class... Args>
static void launch_k(bool pdl, void (*k)(KArgs...), dim3 grid, dim3 block, cudaStream_t st, Args... args) {
    cudaLaunchConfig_t c = {};
    c.gridDim = grid; c.blockDim = block; c.dynamicSmemBytes = 0; c.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    c.attrs = at; c.numAttrs = pdl ? 1 : 0;
    CK(cudaLaunchKernelEx(&c, k, args...));
}

// router launches: BF16 weights when the loader stored them as BF16 (exact), else F32
static void router_dec(dim3 grid, cudaStream_t st, const DT& wr, const DT& sg, const float* x, float* logits,
                       unsigned int* ticket, MoeRoute* route) {
    if (wr.type == T_BF16) k_router2<uint16_t><<<grid, 128, 0, st>>>((const uint16_t*)wr.d, (const uint16_t*)sg.d, x, logits, ticket, route);
    else k_router2<float><<<grid, 128, 0, st>>>(wr.f(), sg.f(), x, logits, ticket, route);
}
static void router_pre(dim3 grid, cudaStream_t st, const DT& wr, const DT& sg, const float* x, int T, float* logits) {
    if (wr.type == T_BF16) k_router_b<uint16_t><<<grid, 128, 0, st>>>((const uint16_t*)wr.d, (const uint16_t*)sg.d, x, T, logits);
    else k_router_b<float><<<grid, 128, 0, st>>>(wr.f(), sg.f(), x, T, logits);
}
// F32 weights whose values are all exactly BF16 (low 16 bits zero) -> stored as BF16; both tensors or neither
static void bf16_exact_pair(DT& a, DT& b, size_t& dev_bytes) {
    auto get = [](const DT& t) {
        const size_t n = (size_t)t.ne[0] * t.ne[1] * t.ne[2];
        std::vector<uint32_t> v(n);
        CK(cudaMemcpy(v.data(), t.d, n * 4, cudaMemcpyDeviceToHost));
        return v;
    };
    if (a.type != T_F32 || b.type != T_F32) return;
    const auto va = get(a), vb = get(b);
    for (uint32_t u : va) if (u & 0xffffu) return;
    for (uint32_t u : vb) if (u & 0xffffu) return;
    const std::pair<DT*, const std::vector<uint32_t>*> both[2] = {{&a, &va}, {&b, &vb}};
    for (const auto& pr : both) {
        DT& t = *pr.first;
        const auto& v = *pr.second;
        std::vector<uint16_t> h(v.size());
        for (size_t i = 0; i < v.size(); ++i) h[i] = (uint16_t)(v[i] >> 16);
        void* d = dmalloc(h.size() * 2);
        CK(cudaMemcpy(d, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaFree((void*)t.d));
        dev_bytes -= h.size() * 2;
        t.d = (const uint8_t*)d; t.type = T_BF16; t.row_bytes = (int)(t.ne[0] * 2);
    }
}

DT Engine::Impl::upload(const std::string& name, int dev, bool to_f32) {
    const GgufTensor& t = trunk->get(name);
    DT r;
    r.type = t.type;
    for (int i = 0; i < 3; ++i) r.ne[i] = t.ne[i];
    r.row_bytes = (int)t.row_bytes();
    r.estride = t.ne[2] > 1 ? t.row_bytes() * t.ne[1] : 0;
    CK(cudaSetDevice(dev == 0 ? cfg.dev0 : cfg.dev1));
    if (to_f32 && t.type == T_F16) {
        size_t n = t.ne[0] * t.ne[1] * t.ne[2];
        std::vector<float> tmp(n);
        for (size_t i = 0; i < n; ++i) tmp[i] = h2f_host(rd16(t.data + 2 * i));
        void* p = dmalloc(n * 4);
        CK(cudaMemcpy(p, tmp.data(), n * 4, cudaMemcpyHostToDevice));
        r.d = (const uint8_t*)p; r.type = T_F32; r.row_bytes = (int)(t.ne[0] * 4);
        bytes_dev[dev] += n * 4;
    } else if (t.type == T_Q8_0 && t.ne[0] % 256 == 0) {
        // repack Q8_0 rows into Q8R superblocks {half d[8]; int8 qs[256]} (same size, 16-byte aligned quants)
        const size_t nrows = (size_t)(t.ne[1] * t.ne[2]), rb = t.row_bytes();
        std::vector<uint8_t> tmp(t.nbytes());
        for (size_t r_ = 0; r_ < nrows; ++r_) {
            const uint8_t* src = t.data + r_ * rb;
            uint8_t* dst = tmp.data() + r_ * rb;
            for (int64_t sb = 0; sb < t.ne[0] / 256; ++sb) {
                uint8_t* o = dst + sb * 272;
                for (int k = 0; k < 8; ++k) {
                    const uint8_t* blk = src + (sb * 8 + k) * 34;
                    o[2 * k] = blk[0]; o[2 * k + 1] = blk[1];
                    memcpy(o + 16 + 32 * k, blk + 2, 32);
                }
            }
        }
        void* p = dmalloc(t.nbytes());
        CK(cudaMemcpy(p, tmp.data(), t.nbytes(), cudaMemcpyHostToDevice));
        r.d = (const uint8_t*)p;
        r.type = T_Q8R_ID;
        bytes_dev[dev] += t.nbytes();
    } else {
        void* p = dmalloc(t.nbytes());
        // copy in 256 MB pieces from the map
        const size_t piece = 256ull << 20;
        for (size_t off = 0; off < t.nbytes(); off += piece)
            CK(cudaMemcpy((uint8_t*)p + off, t.data + off, std::min(piece, t.nbytes() - off), cudaMemcpyHostToDevice));
        r.d = (const uint8_t*)p;
        bytes_dev[dev] += t.nbytes();
    }
    CK(cudaSetDevice(cfg.dev0));
    return r;
}

void tune_process_for_latency(bool verbose);
void* read_file_region(const char* path, unsigned long long offset, size_t n, bool verbose);

Engine::Impl::Impl(const EngineConfig& c) : cfg(c) {
    max_slots = std::max(1, std::min(Q4_MAX_BATCH, cfg.max_slots));
    slot_st.resize(max_slots);
    int ndev = 0;
    CK(cudaGetDeviceCount(&ndev));
    if (ndev <= 0) throw std::runtime_error("no CUDA GPUs detected");
    if (cfg.dev0 < 0 || cfg.dev0 >= ndev) throw std::runtime_error("invalid gpu0 device index");
    has_dev1 = (ndev > 1 && cfg.dev1 >= 0 && cfg.dev1 != cfg.dev0 && cfg.dev1 < ndev && cfg.split_layer != 40);
    if (!has_dev1) cfg.split_layer = 40;
    tune_process_for_latency(c.verbose);
    auto t0 = std::chrono::steady_clock::now();
    trunk = std::make_unique<GgufFile>(cfg.trunk_path);
    engram = std::make_unique<GgufFile>(cfg.engram_path);
    if (trunk->kv("general.architecture").s != "qwen4exp") throw std::runtime_error("not a qwen4exp model");
    eps = (float)trunk->kv_float("qwen4exp.attention.layer_norm_rms_epsilon");
    rope_base = (float)trunk->kv_float("qwen4exp.rope.freq_base");
    n_rot = (int)trunk->kv_int("qwen4exp.rope.dimension_count");
    if (trunk->has_kv("qwen4exp.rope.dimension_sections")) {  // M-RoPE sections (t, h, w): rope_p in kernels_decode.cuh
        const auto& sec = trunk->kv("qwen4exp.rope.dimension_sections").ai;
        int ms[3] = {11, 11, 10};
        for (int i = 0; i < 3 && i < (int)sec.size(); ++i) ms[i] = (int)sec[i];
        CK(cudaSetDevice(cfg.dev0));
        CK(cudaMemcpyToSymbol(g_msec, ms, sizeof(ms)));
    }
    ple_layer = (int)trunk->kv("qwen4exp.ple.layers").ai[0];
    ple_eos = trunk->kv_int("qwen4exp.ple.eos_token_id");
    for (int i = 0; i < 3; ++i) ple_mult[i] = (uint64_t)trunk->kv("qwen4exp.ple.layer_multipliers").ai[i];
    for (int i = 0; i < 16; ++i) {
        ple_off[i] = trunk->kv("qwen4exp.ple.head_offsets").ai[i];
        ple_voc[i] = trunk->kv("qwen4exp.ple.head_vocab_sizes").ai[i];
    }
    tok_embd = &trunk->get("token_embd.weight");
    n_vocab = (int)tok_embd->ne[1];
    ple_tab = &engram->get("per_layer_token_embd.weight");
    // the n-gram rows are random reads: keep the whole table (and the embedding) in RAM, not behind the file map
    ple_data = (const uint8_t*)read_file_region(cfg.engram_path.c_str(), (unsigned long long)(ple_tab->data - engram->base()),
                                                ple_tab->nbytes(), cfg.verbose);
    if (!ple_data) { fprintf(stderr, "[whizzfer] warning: n-gram table not loaded into RAM, using the file map\n"); ple_data = ple_tab->data; }
    tok_data = (const uint8_t*)read_file_region(cfg.trunk_path.c_str(), (unsigned long long)(tok_embd->data - trunk->base()),
                                                tok_embd->nbytes(), cfg.verbose);
    if (!tok_data) tok_data = tok_embd->data;
    const auto& rec = trunk->kv("qwen4exp.attention.recurrent_layers").ai;

    // ---- placement: routed experts of layers >= split on dev1
    size_t exp_bytes = 0;
    for (const char* n : {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"}) exp_bytes += trunk->get(std::string("blk.0.") + n + ".weight").nbytes();
    trk_exp = exp_bytes / NEXP;
    for (auto& t : trunk->tensors()) {  // what a pass reads: everything but token rows and routed experts
        if (t.name.find("token_embd") != std::string::npos) continue;
        const bool mtp_t = t.name.rfind("blk.40.", 0) == 0, ex = t.name.find("_exps.") != std::string::npos;
        if (mtp_t) (ex ? trk_mtp_exp : trk_mtp_dense) += t.nbytes();
        else if (!ex) trk_dense += t.nbytes();
    }
    int split = cfg.split_layer;
    size_t free0 = 0, tot0 = 0, free1 = 0, tot1 = 0;
    if (has_dev1) { CK(cudaSetDevice(cfg.dev1)); CK(cudaMemGetInfo(&free1, &tot1)); }
    CK(cudaSetDevice(cfg.dev0)); CK(cudaMemGetInfo(&free0, &tot0));
    {
        int ccm = 0;
        CK(cudaDeviceGetAttribute(&ccm, cudaDevAttrComputeCapabilityMajor, cfg.dev0));
        const char* e = getenv("WHIZZFER_PDL");
        const char* h = getenv("WHIZZFER_HCPF");
        g_pdl = ccm >= 9 && !(e && e[0] == '0');
        g_hcpf = !(h && h[0] == '0');
        const char* r16 = getenv("WHIZZFER_ROUTER16");
        g_router16 = !(r16 && r16[0] == '0');
        const char* dh = getenv("WHIZZFER_DHEAD");
        g_dhead = !(dh && dh[0] == '0');
        const char* hv = getenv("WHIZZFER_HCPFV");
        g_hcpfv = !(hv && hv[0] == '0');
        if (const char* e = getenv("WHIZZFER_HCPFW")) g_hcpfw = e[0] != '0';
        if (const char* e = getenv("WHIZZFER_HCPFB")) g_hcpfb = atoi(e);
        if (const char* e = getenv("WHIZZFER_XWF")) g_xwf = atoi(e);
        if (const char* e = getenv("WHIZZFER_GDNPF")) g_gdnpf = atoi(e);
        if (const char* e = getenv("WHIZZFER_MTPKVB")) g_mtpkvb = atoi(e);
        if (const char* e = getenv("WHIZZFER_LMS")) g_lms = atoi(e);
        if (const char* e = getenv("WHIZZFER_DSKETCH")) g_dsketch = e[0] != '0';
        if (const char* e = getenv("WHIZZFER_DSKETCH_DELTA")) g_dsk_delta = (float)atof(e);
        if (const char* e = getenv("WHIZZFER_LMSK")) { if (e[0] == 'p') g_lsk_probe = true; else g_lsk = (float)atof(e); }
        if (const char* e = getenv("WHIZZFER_LMSK_PD")) g_lsk_pd = (float)atof(e);
        if (const char* e = getenv("WHIZZFER_MOEWI")) g_moewi = e[0] != '0';
        if (const char* e = getenv("WHIZZFER_HCG")) { g_hcg = atoi(e); if (g_hcg != 2 && g_hcg != 4) g_hcg = 0; }
        if (const char* e = getenv("WHIZZFER_DN1")) g_dn1 = e[0] != '0';
        if (const char* e = getenv("WHIZZFER_DD0")) g_dd0 = e[0] != '0';
        if (const char* e = getenv("WHIZZFER_SKIP")) {
            static const char* names[SK_N] = {"hc", "gdn_in", "gdn_core", "gdn_out", "attn_in", "attn_core", "attn_out",
                                              "router", "moe", "lm_head", "ple", "remote", "mtp_kv", "drafts", "head"};
            std::string s = e;
            size_t a = 0;
            while (a <= s.size()) {
                size_t b = s.find(',', a);
                if (b == std::string::npos) b = s.size();
                const std::string nm = s.substr(a, b - a);
                for (int i = 0; i < SK_N; ++i) if (nm == names[i]) g_skip |= 1u << i;
                a = b + 1;
            }
            if (g_skip) fprintf(stderr, "[whizzfer] TIMING ABLATION: parts left out (mask 0x%x), output is wrong\n", g_skip);
        }
        if (cfg.verbose && (g_hcg || g_dn1 || g_dd0))
            fprintf(stderr, "[whizzfer] verify options: hc token groups %d, 3070 dedup down %d, 5070 Ti dedup experts %d\n",
                    g_hcg, (int)g_dn1, (int)g_dd0);
        if (const char* e = getenv("WHIZZFER_GEMV_RW")) g_gemv_rw = atoi(e);
        if (const char* e = getenv("WHIZZFER_GEMV_RWV")) g_gemv_rwv = atoi(e);
        if (const char* e = getenv("WHIZZFER_GEMV_RWV_NT")) sscanf(e, "%d,%d", &g_gemv_rwv_nt, &g_gemv_rwv_nt4);
        if (const char* e = getenv("WHIZZFER_GEMV_RWV_MAX")) g_gemv_rwv_max = atoi(e);
        if (const char* e = getenv("WHIZZFER_GEMVX")) sscanf(e, "%d,%d,%d", &g_gemvx, &g_gemvx_nt0, &g_gemvx_nt1);
        if (const char* e = getenv("WHIZZFER_GEMV_RW8")) sscanf(e, "%d,%d", &g_gemv_rw8_lo, &g_gemv_rw8_hi);
        const char* g2 = getenv("WHIZZFER_GDNV2");
        g_gdnv2 = !(g2 && g2[0] == '0');
        if (const char* e = getenv("WHIZZFER_GDNV3")) g_gdnv3 = e[0] != '0';
        if (const char* e = getenv("WHIZZFER_GDNCD")) g_gdncd = e[0] != '0';
        const char* pf = getenv("WHIZZFER_PF_MB");
        if (pf) g_pf_mb = std::max(0, atoi(pf));
        const char* pfv = getenv("WHIZZFER_PF_MB_V");
        if (pfv) g_pf_mb_v = std::max(0, atoi(pfv));
        const char* bp = getenv("WHIZZFER_BPF");
        if (bp) g_bpf = bp[0] != '0';
        const char* bpv = getenv("WHIZZFER_BPF_V");
        if (bpv) g_bpf_v = bpv[0] != '0';
        if (const char* e = getenv("WHIZZFER_BPF_MB")) g_bpf_mb = std::max(1, atoi(e));
        if (const char* e = getenv("WHIZZFER_BPF_SEL")) g_bpf_sel = atoi(e);
        if (const char* e = getenv("WHIZZFER_BPF_RATE")) g_bpf_rate = std::max(0, atoi(e));
        if (const char* e = getenv("WHIZZFER_BPF_BLOCKS")) {
            int a = g_bpf_blocks, b = g_bpf_blocks_v;
            if (sscanf(e, "%d,%d", &a, &b) == 1) b = g_bpf_blocks_v;
            g_bpf_blocks = std::min(64, std::max(1, a));
            g_bpf_blocks_v = std::min(64, std::max(1, b));
        }
        const char* tf = getenv("WHIZZFER_TOKFAST");
        if (tf && tf[0] == '0') {
            std::vector<int> dvs = {cfg.dev0};
            if (has_dev1) dvs.push_back(cfg.dev1);
            for (int dv : dvs) {
                const int z = 0;
                CK(cudaSetDevice(dv));
                CK(cudaMemcpyToSymbol(d_tok_fast, &z, sizeof(int)));
            }
        }
        if (cfg.verbose && (e || h)) fprintf(stderr, "[whizzfer] hc prefetch %s, programmatic dependent launch %s\n",
                                             g_hcpf ? "on" : "off", g_pdl ? "on" : "off");
    }
    if (split < 0) {
        // everything that is not a routed expert of blocks 0..39 (no MTP, no token_embd) goes to dev0
        size_t dense = 0;
        for (auto& t : trunk->tensors()) {
            const bool mtp_t = t.name.rfind("blk.40.", 0) == 0;
            if ((mtp_t && !cfg.mtp) || t.name == "token_embd.weight") continue;
            if (!mtp_t && t.name.find("_exps.") != std::string::npos) continue;
            dense += t.nbytes();
        }
        size_t kv = (size_t)max_slots * ((size_t)cfg.max_ctx * 20480 + (6ull << 20));
        if (cfg.mtp) kv += (size_t)(cfg.max_ctx + 8) * 2048 + (48ull << 20) + (size_t)(NTV - 4) * (5ull << 20);  // MTP KV + indexer caches, verify buffers (~4.3 MB a token)
        if (cfg.kv8 || cfg.pool16) {
            // per token: attention cache, pooled indexer keys, tiled prefill block scores (ring idx_raw is fixed ~5.5 MiB)
            const size_t per_tok = (cfg.kv8 ? 10880 : 20480) + (cfg.pool16 ? 640 : 1280);
            const size_t score_t = (size_t)std::min(Impl::QSA_SCORE_TILE, std::max(1, std::min(TMAX, cfg.prefill_chunk)));
            kv = (size_t)max_slots * ((size_t)cfg.max_ctx * per_tok + (6ull << 20)) + (size_t)cfg.max_ctx * score_t;
            if (cfg.mtp) kv += (size_t)(cfg.max_ctx + 8) * ((cfg.kv8 ? 1088 : 2048) + (cfg.pool16 ? 64 : 128)) +
                               (48ull << 20) + (size_t)(NTV - 4) * (5ull << 20);
        }
        const size_t state = (size_t)max_slots * (30ull * (2ull << 20) + (8ull << 20));
        size_t reserve = 900ull << 20;
        if (cfg.kv8 || cfg.pool16) {
            // ~373 MiB of other buffers and headroom + the prefill buffers (~527 MiB at 1,024-token chunks, scaling
            // with the chunk); same 900 MiB at the default chunk
            const int ch = std::max(1, std::min(TMAX, cfg.prefill_chunk));
            reserve = (373ull << 20) + (527ull << 20) * (size_t)ch / TMAX;
        }
        const size_t avail0 = free0 > dense + kv + state + reserve ? free0 - dense - kv - state - reserve : 0;
        int n0 = (int)std::min<size_t>(40, avail0 / exp_bytes);
        split = n0;
        const size_t need1 = (size_t)(40 - n0) * exp_bytes + (400ull << 20);
        if (n0 < 40 && need1 > free1)
            throw std::runtime_error("model does not fit on the two GPUs at this context size (the main GPU would keep " +
                                     std::to_string(n0) + " layers' experts, the second GPU holds at most " +
                                     std::to_string((int)((free1 - std::min(free1, (size_t)(400ull << 20))) / exp_bytes)) +
                                     "; try kv8 + pool16, a smaller prefill chunk, no MTP head, or a smaller context)");
    }
    if (cfg.verbose) {
        if (has_dev1)
            fprintf(stderr, "[whizzfer] free VRAM dev0 %.2f GiB dev1 %.2f GiB; experts per layer %.1f MiB; layers 0-%d experts on dev0, %d-39 on dev1; max_slots %d\n",
                    free0 / 1073741824.0, free1 / 1073741824.0, exp_bytes / 1048576.0, split - 1, split, max_slots);
        else
            fprintf(stderr, "[whizzfer] single-GPU mode (dev0=%d, free VRAM %.2f GiB); all 40 layers on dev0; max_slots %d\n",
                    cfg.dev0, free0 / 1073741824.0, max_slots);
    }

    L.resize(n_layer);
    for (int il = 0; il < n_layer; ++il) {
        Layer& y = L[il];
        auto nm = [&](const char* s) { return "blk." + std::to_string(il) + "." + s; };
        y.recur = rec[il] != 0;
        y.hc_an = upload(nm("hc_attn_norm.weight"), 0);
        y.hc_adi = upload(nm("hc_attn_down_inject.weight"), 0);
        y.hc_aup = upload(nm("hc_attn_up.weight"), 0);
        y.hc_fn = upload(nm("hc_ffn_norm.weight"), 0);
        y.hc_fdi = upload(nm("hc_ffn_down_inject.weight"), 0);
        y.hc_fup = upload(nm("hc_ffn_up.weight"), 0);
        if (y.recur) {
            y.gdn_idx = n_gdn++;
            y.qkvz = upload(nm("attn_qkv_gate.weight"), 0);
            y.ba = upload(nm("ssm_beta_alpha.weight"), 0);
            y.conv = upload(nm("ssm_conv1d.weight"), 0);
            y.dt = upload(nm("ssm_dt.bias"), 0);
            y.a = upload(nm("ssm_a"), 0);
            y.ssm_norm = upload(nm("ssm_norm.weight"), 0);
            y.ssm_out = upload(nm("ssm_out.weight"), 0);
        } else {
            y.attn_idx = n_attn++;
            y.wq = upload(nm("attn_q.weight"), 0);
            y.wk = upload(nm("attn_k.weight"), 0);
            y.wv = upload(nm("attn_v.weight"), 0);
            y.wo = upload(nm("attn_output.weight"), 0);
            y.qn = upload(nm("attn_q_norm.weight"), 0);
            y.kn = upload(nm("attn_k_norm.weight"), 0);
            y.iq = upload(nm("indexer.q_proj.weight"), 0);
            y.ik = upload(nm("indexer.k_proj.weight"), 0);
            y.iqn = upload(nm("indexer.q_norm.weight"), 0);
            y.ikn = upload(nm("indexer.k_norm.weight"), 0);
            if (y.iq.type != T_BF16 || y.ik.type != T_BF16) throw std::runtime_error("indexer weights not BF16");
        }
        if (il == ple_layer) {
            y.ple_key = upload(nm("ple_key.weight"), 0);
            y.ple_val = upload(nm("ple_value.weight"), 0);
            y.ple_nk = upload(nm("ple_norm_key.weight"), 0);
            y.ple_nq = upload(nm("ple_norm_query.weight"), 0);
            y.ple_nc = upload(nm("ple_norm_conv.weight"), 0);
            y.ple_conv = upload(nm("ple_conv1d.weight"), 0, true);
        }
        y.router = upload(nm("ffn_gate_inp.weight"), 0);
        y.sg = upload(nm("ffn_gate_inp_shexp.weight"), 0);
        if (g_router16) bf16_exact_pair(y.router, y.sg, bytes_dev[0]);
        y.gate_s = upload(nm("ffn_gate_shexp.weight"), 0);
        y.up_s = upload(nm("ffn_up_shexp.weight"), 0);
        y.down_s = upload(nm("ffn_down_shexp.weight"), 0);
        y.moe_dev = il >= split ? 1 : 0;
        y.gate_e = upload(nm("ffn_gate_exps.weight"), y.moe_dev);
        y.up_e = upload(nm("ffn_up_exps.weight"), y.moe_dev);
        y.down_e = upload(nm("ffn_down_exps.weight"), y.moe_dev);
        // type checks for the kernels instantiated below
        if (y.gate_e.type != T_IQ4_XS || y.up_e.type != T_IQ4_XS || y.down_e.type != T_Q4_K)
            throw std::runtime_error("layer " + std::to_string(il) + ": expert types not IQ4_XS/IQ4_XS/Q4_K (this build)");
        if (y.gate_s.type != T_Q8R_ID || y.down_s.type != T_Q8R_ID || y.hc_adi.type != T_Q8R_ID || y.hc_aup.type != T_Q6_K)
            throw std::runtime_error("layer " + std::to_string(il) + ": unexpected dense types");
        if (y.recur && (y.qkvz.type != T_Q5_K || y.ba.type != T_Q8R_ID || y.ssm_out.type != T_Q8R_ID))
            throw std::runtime_error("unexpected GDN types");
        if (!y.recur && (y.wq.type != T_Q8R_ID || y.wk.type != T_Q8R_ID || y.wv.type != T_Q8R_ID || y.wo.type != T_Q8R_ID))
            throw std::runtime_error("unexpected attention types");
    }
    if (cfg.mtp) load_mtp();
    out_hc_norm = upload("output_hc_norm.weight", 0);
    out_hc_down = upload("output_hc_down.weight", 0);
    out_hc_up = upload("output_hc_up.weight", 0);
    output = upload("output.weight", 0);
    if (out_hc_down.type != T_Q8R_ID || out_hc_up.type != T_Q8R_ID || output.type != T_Q6_K)
        throw std::runtime_error("unexpected head types");
    alloc_buffers();
    if (mtp_on) alloc_spec();
    if (cfg.hot_mb > 0 && !cfg.hot_path.empty()) load_hot();
    if (mtp_on) make_dhead();
    if (mtp_on) make_dsketch();
    setup_lms();
    build_pf();
    build_bpf();
    init_rtab();
    if (!cfg.mmproj.empty()) {
        // after everything else: the prefill buffers are allocated lazily on dev0, so the encoder goes to dev1 first
        // and to dev0 only with room to spare
        if (!pb_ready) alloc_prefill();
        std::vector<int> vdevs = has_dev1 ? std::vector<int>{cfg.dev1, cfg.dev0} : std::vector<int>{cfg.dev0};
        vis = std::make_unique<VisionEncoder>(cfg.mmproj, vdevs, 384, cfg.verbose);
        CK(cudaSetDevice(cfg.dev0));
    }
    auto t1 = std::chrono::steady_clock::now();
    if (cfg.verbose)
        fprintf(stderr, "[whizzfer] loaded in %.1f s: dev0 %.2f GiB weights, dev1 %.2f GiB weights, ctx %d\n",
                std::chrono::duration<double>(t1 - t0).count(), bytes_dev[0] / 1073741824.0, bytes_dev[1] / 1073741824.0,
                cfg.max_ctx);
}

void Engine::Impl::alloc_buffers() {
    CK(cudaSetDevice(cfg.dev0));
    auto q8 = [](int K) { Q8 q; q.q = (int8_t*)dmalloc(K); q.d = (float*)dmalloc(K / 32 * 4); q.s = (float*)dmalloc(K / 32 * 4); return q; };
    res = (float*)dmalloc(HCD * 4); mixed = (float*)dmalloc(NE * 4); lo = (float*)dmalloc(512 * 4); rstd = (float*)dmalloc(64);
    qkvz = (float*)dmalloc((12288 + 64) * 4); o = (float*)dmalloc(4096 * 4); qkv = (float*)dmalloc(9216 * 4);
    qatt = (float*)dmalloc(4096 * 4); att = (float*)dmalloc(4096 * 4);
    pm = (float*)dmalloc(16 * ATT_NSPLIT * 4); pl = (float*)dmalloc(16 * ATT_NSPLIT * 4);
    po = (float*)dmalloc((size_t)16 * ATT_NSPLIT * 256 * 4);
    rlog = (float*)dmalloc(260 * 4); h = (float*)dmalloc(9 * FFE * 4); ext = (float*)dmalloc(NE * 4);
    pkey = (float*)dmalloc(HCD * 4); pval = (float*)dmalloc(NE * 4); pst = (float*)dmalloc(64);
    logits = (float*)dmalloc((size_t)n_vocab * 4); in_dev = (float*)dmalloc(2 * NE * 4);
    pos_dev = (int*)dmalloc(16); ticket = (unsigned int*)dmalloc(16); best = (unsigned long long*)dmalloc(16);
    route = (MoeRoute*)dmalloc(sizeof(MoeRoute));
    xq = (int8_t*)dmalloc(NE); xd = (float*)dmalloc(64 * 4); xs = (float*)dmalloc(64 * 4);
    part = (float*)dmalloc(8 * 260 * 4); lo_f = (float*)dmalloc(260 * 4);
    mixed_q = q8(NE); o_q = q8(4096); att_q = q8(4096); h_q = q8(9 * FFE);
    step_dev0 = (unsigned int*)dmalloc(16);
    gdn_S = (float*)dmalloc((size_t)max_slots * n_gdn * 32 * 128 * 128 * 4);
    gdn_pend = (int*)dmalloc(4);
    gdn_pcnt = (int*)dmalloc(32 * 4);
    gdn_ring = (float*)dmalloc((size_t)max_slots * n_gdn * 4 * 8192 * 4);
    ple_ring = (float*)dmalloc((size_t)max_slots * 16 * HCD * 4);
    idx_raw = (__half*)dmalloc((size_t)max_slots * n_attn * IDX_RAW_RING * 128 * 2);
    idx_pool = dmalloc((size_t)max_slots * n_attn * (cfg.max_ctx / 4 + 1) * 128 * (cfg.pool16 ? 2 : 4));
    qi_raw = (float*)dmalloc(512 * 4); ki_raw = (float*)dmalloc(128 * 4); qi = (float*)dmalloc(512 * 4);
    qsa_scores = (float*)dmalloc((size_t)(cfg.max_ctx / 4 + 1) * 4);
    qsa_sel = (int*)dmalloc(QSA_SEL * 4); qsa_nsel = (int*)dmalloc(16);
    kc = dmalloc((size_t)max_slots * n_attn * cfg.max_ctx * 512 * (cfg.kv8 ? 1 : 2));
    vc = dmalloc((size_t)max_slots * n_attn * cfg.max_ctx * 512 * (cfg.kv8 ? 1 : 2));
    if (cfg.kv8) {  // an fp16 scale per 32 values: 2 kv heads x 8 per position
        kcs = (__half*)dmalloc((size_t)max_slots * n_attn * cfg.max_ctx * 16 * 2);
        vcs = (__half*)dmalloc((size_t)max_slots * n_attn * cfg.max_ctx * 16 * 2);
    }
    CK(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&ev_to1, cudaEventDisableTiming));
    if (hg_on) { CK(cudaEventCreate(&hg_ev[0])); CK(cudaEventCreate(&hg_ev[1])); }
    if (has_dev1) {
        CK(cudaSetDevice(cfg.dev1));
        xq1 = (int8_t*)dmalloc(NE); xd1 = (float*)dmalloc(64 * 4); xs1 = (float*)dmalloc(64 * 4);
        h1 = (float*)dmalloc(9 * FFE * 4); part1 = (float*)dmalloc(NE * 4); route1 = (MoeRoute*)dmalloc(sizeof(MoeRoute));
        x1_q = q8(NE); h1_q = q8(9 * FFE);
        step_dev1 = (unsigned int*)dmalloc(16);
        CK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));
        CK(cudaEventCreateWithFlags(&ev_to0, cudaEventDisableTiming));
    }
    // the dedup MoE kernels of a full verify pass need more than the default 48 KB of shared memory (down: ~49 KB at
    // NTV = 8); opt in on active cards
    {
        std::vector<int> dvs = {cfg.dev0};
        if (has_dev1) dvs.push_back(cfg.dev1);
        for (int dev : dvs) {
            CK(cudaSetDevice(dev));
            CK(cudaFuncSetAttribute(k_moe_dn_d<T_Q4_K, T_Q8R_ID>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    NTV * MOE_DN_SMEM_PER_T));
            CK(cudaFuncSetAttribute(k_moe_gu_d<T_IQ4_XS, T_Q8R_ID>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    NTV * MOE_GU_SMEM_PER_T));
            CK(cudaFuncSetAttribute(k_moe_dn_dw<T_Q4_K, T_Q8R_ID>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    NTV * MOE_DN_SMEM_PER_T));
            CK(cudaFuncSetAttribute(k_moe_gu_dw<T_IQ4_XS, T_Q8R_ID>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    NTV * MOE_GU_SMEM_PER_T));
        }
    }
    CK(cudaSetDevice(cfg.dev0));
    CK(cudaHostAlloc(&in_host, 2 * NE * 4, cudaHostAllocPortable));
    CK(cudaHostAlloc(&pos_host, 16, cudaHostAllocPortable));
    CK(cudaHostAlloc(&best_host, 16, cudaHostAllocPortable));
    CK(cudaHostAlloc(&xch, NE + 128 * 4 + sizeof(MoeRoute) + 64, cudaHostAllocPortable));
    CK(cudaHostAlloc(&xch_part, NE * 4, cudaHostAllocPortable));
    CK(cudaHostAlloc(&step_host, 16, cudaHostAllocPortable));
    CK(cudaHostAlloc(&xerr, 16, cudaHostAllocPortable | cudaHostAllocMapped));
    *xerr = 0;
    slot_of.assign(n_layer, -1);
    for (int il = 0; il < n_layer; ++il) if (L[il].moe_dev == 1) slot_of[il] = n_remote++;
    if (n_remote) {
        CK(cudaHostAlloc(&slots, sizeof(XchSlot) * n_remote, cudaHostAllocPortable | cudaHostAllocMapped));
        memset(slots, 0, sizeof(XchSlot) * n_remote);
    }
    if (has_dev1) { CK(cudaSetDevice(cfg.dev1)); CK(cudaDeviceSynchronize()); }
    CK(cudaSetDevice(cfg.dev0)); CK(cudaDeviceSynchronize());
}

Engine::Impl::~Impl() {
    if (graph) cudaGraphExecDestroy(graph);
    if (graph1) cudaGraphExecDestroy(graph1);
    if (rtab_mode == 1 && cudaSetDevice(cfg.dev0) == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess) {
        std::vector<MoeRoute> h((size_t)RTAB_NPOS * n_layer);
        if (cudaMemcpy(h.data(), rtab, h.size() * sizeof(MoeRoute), cudaMemcpyDeviceToHost) == cudaSuccess)
            if (FILE* f = fopen(rtab_path.c_str(), "wb")) { fwrite(h.data(), sizeof(MoeRoute), h.size(), f); fclose(f); }
    }
}

void Engine::Impl::init_rtab() {
    const char* rec = getenv("WHIZZFER_ROUTE_REC");
    const char* play = getenv("WHIZZFER_ROUTE_PLAY");
    if (!(rec && *rec) && !(play && *play)) return;
    CK(cudaSetDevice(cfg.dev0));
    const size_t n = (size_t)RTAB_NPOS * n_layer;
    rtab = (MoeRoute*)dmalloc(n * sizeof(MoeRoute));
    if (play && *play) {
        std::vector<MoeRoute> h(n);
        FILE* f = fopen(play, "rb");
        if (!f || fread(h.data(), sizeof(MoeRoute), n, f) != n) throw std::runtime_error("WHIZZFER_ROUTE_PLAY: cannot read the table");
        fclose(f);
        CK(cudaMemcpy(rtab, h.data(), n * sizeof(MoeRoute), cudaMemcpyHostToDevice));
        rtab_mode = 2;
        fprintf(stderr, "[whizzfer] TIMING ABLATION: routes replayed from %s\n", play);
    } else {
        rtab_mode = 1;
        rtab_path = rec;
        fprintf(stderr, "[whizzfer] routes recorded to %s at exit\n", rec);
    }
}

// ------------------------------------------------------------------ launch helpers
template <int K, int T0, int T1 = T0, int T2 = T0, class Out>
static void gemvq(cudaStream_t st, const Segs& sg, const Q8& in, Out out) {
    int rows = 0;
    for (int i = 0; i < sg.n; ++i) rows += sg.s[i].rows;
    if constexpr (GemvShape<K>::LPR == 32) {
        switch (gemv_rw_pick(g_gemv_rw, rows)) {
            case 4: k_gemvq_rw<K, 4, T0, T1, T2, Out><<<(rows + 31) / 32, 256, 0, st>>>(sg, rows, in, out); return;
            case 8: k_gemvq_rw<K, 8, T0, T1, T2, Out><<<(rows + 63) / 64, 256, 0, st>>>(sg, rows, in, out); return;
            default: break;  // 2: k_gemvq
        }
    }
    const int rows_per_block = GemvShape<K>::ROWS_PER_BLOCK;
    k_gemvq<K, T0, T1, T2, Out><<<(rows + rows_per_block - 1) / rows_per_block, 256, 0, st>>>(sg, rows, in, out);
}
template <int K, int RWO, int T0, int T1, int T2, class Out>
static void gemvq_v_rw(cudaStream_t st, const Segs& sg, int rows, int NT, const Q8B& b, Out out) {
    constexpr int RPB = RWO ? 8 * RWO : GemvShape<K>::ROWS_PER_BLOCK;
    const int grid = (rows + RPB - 1) / RPB;
    if constexpr (GemvShape<K>::LPR == 32) {
        if (g_gemvx && gemvx_on(rows, NT)) {
            switch (NT) {
                case 1: k_gemvq_vx<K, 1, T0, T1, T2, Out, RWO><<<grid, 256, 0, st>>>(sg, rows, b, out); return;
                case 2: k_gemvq_vx<K, 2, T0, T1, T2, Out, RWO><<<grid, 256, 0, st>>>(sg, rows, b, out); return;
                case 3: k_gemvq_vx<K, 3, T0, T1, T2, Out, RWO><<<grid, 256, 0, st>>>(sg, rows, b, out); return;
                case 4: k_gemvq_vx<K, 4, T0, T1, T2, Out, RWO><<<grid, 256, 0, st>>>(sg, rows, b, out); return;
                case 5: k_gemvq_vx<K, 5, T0, T1, T2, Out, RWO><<<grid, 256, 0, st>>>(sg, rows, b, out); return;
                case 6: k_gemvq_vx<K, 6, T0, T1, T2, Out, RWO><<<grid, 256, 0, st>>>(sg, rows, b, out); return;
                case 7: k_gemvq_vx<K, 7, T0, T1, T2, Out, RWO><<<grid, 256, 0, st>>>(sg, rows, b, out); return;
                default: k_gemvq_vx<K, 8, T0, T1, T2, Out, RWO><<<grid, 256, 0, st>>>(sg, rows, b, out); return;
            }
        }
    }
    switch (NT) {
        case 1: k_gemvq_v<K, 1, T0, T1, T2, Out, RWO><<<grid, 256, 0, st>>>(sg, rows, b, out); break;
        case 2: k_gemvq_v<K, 2, T0, T1, T2, Out, RWO><<<grid, 256, 0, st>>>(sg, rows, b, out); break;
        case 3: k_gemvq_v<K, 3, T0, T1, T2, Out, RWO><<<grid, 256, 0, st>>>(sg, rows, b, out); break;
        case 4: k_gemvq_v<K, 4, T0, T1, T2, Out, RWO><<<grid, 256, 0, st>>>(sg, rows, b, out); break;
        case 5: k_gemvq_v<K, 5, T0, T1, T2, Out, RWO><<<grid, 256, 0, st>>>(sg, rows, b, out); break;
        case 6: k_gemvq_v<K, 6, T0, T1, T2, Out, RWO><<<grid, 256, 0, st>>>(sg, rows, b, out); break;
        case 7: k_gemvq_v<K, 7, T0, T1, T2, Out, RWO><<<grid, 256, 0, st>>>(sg, rows, b, out); break;
        default: k_gemvq_v<K, 8, T0, T1, T2, Out, RWO><<<grid, 256, 0, st>>>(sg, rows, b, out); break;
    }
    static_assert(NTV == 8, "gemvq_v dispatches 1..8 tokens");
}
template <int K, int T0, int T1 = T0, int T2 = T0, class Out>
static void gemvq_v(cudaStream_t st, const Segs& sg, int NT, const Q8& in, Out out) {
    int rows = 0;
    for (int i = 0; i < sg.n; ++i) rows += sg.s[i].rows;
    const Q8B b{in.q, in.d, in.s};
    if constexpr (GemvShape<K>::LPR == 32) {
        switch (gemv_rwv_pick(rows, NT, T0 == T_Q8R_ID)) {
            case 4: gemvq_v_rw<K, 4, T0, T1, T2, Out>(st, sg, rows, NT, b, out); return;
            case 8: gemvq_v_rw<K, 8, T0, T1, T2, Out>(st, sg, rows, NT, b, out); return;
            default: break;  // 2: GemvShape's
        }
    }
    gemvq_v_rw<K, 0, T0, T1, T2, Out>(st, sg, rows, NT, b, out);
}
static Segs seg1(const DT& t, int out_off = 0) {
    Segs s; s.n = 1; s.s[0] = {t.d, (int)t.ne[1], t.row_bytes, out_off}; return s;
}

// [embedding | n-gram rows] of a token whose two predecessors are p1, p2 (-1: none)
void Engine::Impl::prepare_row(int token, int64_t p1, int64_t p2, float* dst) {
    deq_row(tok_embd->type, tok_data + (size_t)token * tok_embd->row_bytes(), dst, NE);
    int64_t ctx[3];
    ctx[0] = token;
    bool cut = false;
    const int64_t prev[2] = {p1, p2};
    for (int s = 1; s < 3; ++s) {
        int64_t t = prev[s - 1];
        cut = cut || t < 0 || t == ple_eos;
        ctx[s] = cut ? ple_eos : t;
    }
    float* pe = dst + NE;
    for (int n = 2; n <= 3; ++n) {
        uint64_t mixed_ = (uint64_t)ctx[0] * ple_mult[0];
        for (int j = 1; j < n; ++j) mixed_ ^= (uint64_t)ctx[j] * ple_mult[j];
        for (int g = 0; g < 8; ++g) {
            const int hh = (n - 2) * 8 + g;
            const int64_t row = (int64_t)(mixed_ % (uint64_t)ple_voc[hh]) + ple_off[hh];
            deq_row(ple_tab->type, ple_data + (size_t)row * ple_tab->row_bytes(), pe + hh * 128, 128);
        }
    }
}

void Engine::Impl::prepare_inputs(int token) {
    const size_t n = hist.size();
    prepare_row(token, n >= 1 ? hist[n - 1] : -1, n >= 2 ? hist[n - 2] : -1, in_host);
    hist.push_back(token);
    *pos_host = pos;
    *step_host = ++step_counter;
    if (tokin_host) *tokin_host = token;
}


// hc mixing: res -> mixed (+ its quantized copy) and lo_f (lo | inject, scaled); NT tokens (grid z / y = token)
template <int TD, int TU>
static void hc_mix_n(cudaStream_t st, const DT& norm, const DT& down, const DT& up, const float* res, float eps,
                     float* part, float* rstd, float* lo_f, float* mixed, const Q8& mixed_q, int NT) {
    const int rows = (int)down.ne[1];
    // the _pf kernels for single tokens only: their 35 KB weight tiles limit blocks per SM, which costs more than the
    // prefetch gains on the NT-token grids of verify passes
    const bool pf = g_hcpf && NT == 1 && down.row_bytes % 128 == 0 && down.row_bytes / 8 <= HC_DN_CHUNK_MAX &&
                    up.row_bytes % 2 == 0 && up.row_bytes <= HC_UP_ROW_MAX && ((uintptr_t)down.d & 15) == 0 &&
                    ((uintptr_t)up.d & 15) == 0;
    const bool pfv = g_hcpfv && NT > 1 && NT <= NTV && down.row_bytes % 128 == 0 &&
                     down.row_bytes / 8 <= HC_DN_CHUNK_MAX && up.row_bytes % 2 == 0 && up.row_bytes <= HC_UP_ROW_MAX &&
                     ((uintptr_t)down.d & 15) == 0 && ((uintptr_t)up.d & 15) == 0;
    if (pfv) {
        // token groups (g_hcg, _pfw kernels only): G tokens a block, grid z = groups (G divides NTV: every row inside)
        const int G = g_hcpfw && g_hcg && NT > g_hcg ? g_hcg : NT;
        const int nz = (NT + G - 1) / G;
        const dim3 gd(8, (rows + 31) / 32, nz), gu(NE / 32, 1, nz);
        switch (G) {
#define HCV(n) case n: \
            if (g_hcpfw && (g_hcpfb & 1)) { \
                launch_k(g_pdl, k_hc_down_pfb<TD, n>, gd, dim3(256), st, down.d, rows, down.row_bytes, res, norm.f(), eps, part, rstd); \
                launch_k(g_pdl, k_hc_up2_pfb<TU, n>, gu, dim3(256), st, up.d, up.row_bytes, (const float*)part, rows, res, \
                         norm.f(), (const float*)rstd, mixed, mixed_q, lo_f); \
                return; \
            } \
            if (g_hcpfw) { \
                launch_k(g_pdl, k_hc_down_pfw<TD, n>, gd, dim3(256), st, down.d, rows, down.row_bytes, res, norm.f(), eps, part, rstd); \
                launch_k(g_pdl, k_hc_up2_pfw<TU, n>, gu, dim3(256), st, up.d, up.row_bytes, (const float*)part, rows, res, \
                         norm.f(), (const float*)rstd, mixed, mixed_q, lo_f); \
                return; \
            } \
            launch_k(g_pdl, k_hc_down_pfv<TD, n>, gd, dim3(256), st, down.d, rows, down.row_bytes, res, norm.f(), eps, part, rstd); \
            launch_k(g_pdl, k_hc_up2_pfv<TU, n>, gu, dim3(256), st, up.d, up.row_bytes, (const float*)part, rows, res, \
                     norm.f(), (const float*)rstd, mixed, mixed_q, lo_f); \
            return;
            HCV(2) HCV(3) HCV(4) HCV(5) HCV(6) HCV(7) HCV(8)
#undef HCV
            default: break;
        }
        static_assert(NTV == 8, "hc_mix_n dispatches 2..8 tokens");
    }
    if (pf && (g_hcpfb & 2)) {
        launch_k(g_pdl, k_hc_down_pfb<TD, 1>, dim3(8, (rows + 31) / 32, 1), dim3(256), st, down.d, rows, down.row_bytes,
                 res, norm.f(), eps, part, rstd);
        launch_k(g_pdl, k_hc_up2_pfb<TU, 1>, dim3(NE / 32, 1, 1), dim3(256), st, up.d, up.row_bytes, (const float*)part,
                 rows, res, norm.f(), (const float*)rstd, mixed, mixed_q, lo_f);
        return;
    }
    if (pf) {
        launch_k(g_pdl, k_hc_down_pf<TD>, dim3(8, (rows + 31) / 32, NT), dim3(256), st, down.d, rows, down.row_bytes,
                 res, norm.f(), eps, part, rstd);
        launch_k(g_pdl, k_hc_up2_pf<TU>, dim3(NE / 32, NT), dim3(256), st, up.d, up.row_bytes, (const float*)part, rows,
                 res, norm.f(), (const float*)rstd, mixed, mixed_q, lo_f);
        return;
    }
    k_hc_down<TD><<<dim3(8, (rows + 31) / 32, NT), 256, 0, st>>>(down.d, rows, down.row_bytes, res, norm.f(), eps, part, rstd);
    k_hc_up2<TU><<<dim3(NE / 32, NT), 256, 0, st>>>(up.d, up.row_bytes, part, rows, res, norm.f(), rstd, mixed, mixed_q, lo_f);
}
template <int TD, int TU>
static void hc_mix(cudaStream_t st, const DT& norm, const DT& down, const DT& up, const float* res, float eps, float* part,
                   float* rstd, float* lo_f, float* mixed, const Q8& mixed_q) {
    hc_mix_n<TD, TU>(st, norm, down, up, res, eps, part, rstd, lo_f, mixed, mixed_q, 1);
}

// dev1 side of an offloaded MoE layer (captured into graph1, or launched directly)
void Engine::Impl::layer_moe(int il) {
    Layer& y = L[il];
    if (!skp(SK_ROUTER)) router_dec((NEXP + 1 + 3) / 4, s0, y.router, y.sg, mixed, rlog, ticket, route);
    route_tab(route, 1, il);
    if (rstat_on) k_route_count<<<1, 32, 0, s0>>>(route, 1, rstat + il * NEXP);
    mark("router");
    if (y.moe_dev == 0 && skp(SK_MOE)) return;
    const float* inject = lo_f + 256;
    if (y.moe_dev != 0 && skp(SK_REMOTE)) {  // ablation: the shared expert only (no send, wait or second-card experts)
        k_moe_gateup2<T_IQ4_XS, T_Q8R_ID><<<dim3(16, 1), 256, 0, s0>>>(nullptr, nullptr, 0, 0, y.gate_s.d, y.up_s.d,
                                                                      y.gate_s.row_bytes, route, 0, mixed_q, h_q);
        k_moe_down2<T_Q4_K, T_Q8R_ID><<<NE / 8, 256, 0, s0>>>(nullptr, 0, 0, y.down_s.d, y.down_s.row_bytes, route, 0, h_q,
                                                            2, nullptr, res, inject, nullptr);
        mark("moe_remote");
        return;
    }
    const bool dd = cfg.moe_dedup == 1, hot = y.n_hot > 0;
    if (y.moe_dev == 0 && dd) {
        gu_d(s0, y, false, route, 1, 3, nullptr, 0, mixed_q, h_q);
        mark("moe_gateup");
        dn_d(s0, y, false, route, 1, 3, nullptr, 0, h_q, nullptr, res, inject, nullptr);
        mark("moe_down");
        return;
    }
    if (y.moe_dev == 0) {
        k_moe_gateup2<T_IQ4_XS, T_Q8R_ID><<<dim3(16, NUSED + 1), 256, 0, s0>>>(
            y.gate_e.d, y.up_e.d, y.gate_e.row_bytes, y.gate_e.estride, y.gate_s.d, y.up_s.d, y.gate_s.row_bytes, route,
            NUSED, mixed_q, h_q);
        mark("moe_gateup");
        k_moe_down2<T_Q4_K, T_Q8R_ID><<<NE / 8, 256, 0, s0>>>(y.down_e.d, y.down_e.row_bytes, y.down_e.estride, y.down_s.d,
                                                           y.down_s.row_bytes, route, NUSED, h_q, 3, nullptr, res, inject, nullptr);
        mark("moe_down");
        return;
    }
    const bool flags = use_flags_now;
    XchSlot* slot = slots + slot_of[il];
    if (flags) {
        k_xsend<<<1, 256, 0, s0>>>(mixed_q, route, slot, step_dev0, il);
    } else {
        uint8_t* hx = xch;
        CK(cudaMemcpyAsync(hx, mixed_q.q, NE, cudaMemcpyDeviceToHost, s0));
        CK(cudaMemcpyAsync(hx + NE, mixed_q.d, 64 * 4, cudaMemcpyDeviceToHost, s0));
        CK(cudaMemcpyAsync(hx + NE + 256, mixed_q.s, 64 * 4, cudaMemcpyDeviceToHost, s0));
        CK(cudaMemcpyAsync(hx + NE + 512, route, sizeof(MoeRoute), cudaMemcpyDeviceToHost, s0));
        CK(cudaEventRecord(ev_to1, s0));
        CK(cudaStreamWaitEvent(s1, ev_to1, 0));
        CK(cudaSetDevice(cfg.dev1));
        CK(cudaMemcpyAsync(x1_q.q, hx, NE, cudaMemcpyHostToDevice, s1));
        CK(cudaMemcpyAsync(x1_q.d, hx + NE, 64 * 4, cudaMemcpyHostToDevice, s1));
        CK(cudaMemcpyAsync(x1_q.s, hx + NE + 256, 64 * 4, cudaMemcpyHostToDevice, s1));
        CK(cudaMemcpyAsync(route1, hx + NE + 512, sizeof(MoeRoute), cudaMemcpyHostToDevice, s1));
        remote_moe(il);
        CK(cudaMemcpyAsync(xch_part, part1, NE * 4, cudaMemcpyDeviceToHost, s1));
        CK(cudaEventRecord(ev_to0, s1));
        CK(cudaSetDevice(cfg.dev0));
    }
    // shared expert (and the hot routed experts) on dev0 meanwhile
    if (dd) gu_d(s0, y, true, route, 1, hot ? 3 : 2, y.hmap0, 1, mixed_q, h_q);
    else k_moe_gateup2<T_IQ4_XS, T_Q8R_ID><<<dim3(16, 1), 256, 0, s0>>>(nullptr, nullptr, 0, 0, y.gate_s.d, y.up_s.d,
                                                                      y.gate_s.row_bytes, route, 0, mixed_q, h_q);
    const bool xwf = (g_xwf & 2) && flags && !dd;  // the shared expert's down sums before the wait (into ext)
    if (xwf) k_moe_down2<T_Q4_K, T_Q8R_ID><<<NE / 8, 256, 0, s0>>>(nullptr, 0, 0, y.down_s.d, y.down_s.row_bytes, route,
                                                                0, h_q, 2, nullptr, nullptr, nullptr, ext);
    l2_touch(il);
    if (xwf) {
        k_xwait_add<<<NE / 256, 256, 0, s0>>>(&slot->seq_out, slot->out, step_dev0, il, ext, res, inject, xerr, 1);
        mark("moe_remote");
        return;
    }
    if (flags) {
        k_xwait<<<1, 256, 0, s0>>>(slot, step_dev0, il, ext, xerr);
    } else {
        CK(cudaStreamWaitEvent(s0, ev_to0, 0));
        CK(cudaMemcpyAsync(ext, xch_part, NE * 4, cudaMemcpyHostToDevice, s0));
    }
    if (dd) dn_d(s0, y, true, route, 1, (hot ? 3 : 2) | 4, y.hmap0, 1, h_q, ext, res, inject, nullptr);
    else k_moe_down2<T_Q4_K, T_Q8R_ID><<<NE / 8, 256, 0, s0>>>(nullptr, 0, 0, y.down_s.d, y.down_s.row_bytes, route, 0, h_q,
                                                            2 | 4, ext, res, inject, nullptr);
    mark("moe_remote");
}

void Engine::Impl::gu_d(cudaStream_t st, const Layer& y, bool hot_w, const MoeRoute* route, int NT, int mode,
                        const int* hmap, int side, const Q8& x, const Q8& h) {
    const DT& g = hot_w ? y.hot_g : y.gate_e;
    const DT& u = hot_w ? y.hot_u : y.up_e;
    const int ny = ((mode & 1) ? NT * NUSED : 0) + ((mode & 2) ? 1 : 0);
    if (g_moewi && NT > 1)
        k_moe_gu_dw<T_IQ4_XS, T_Q8R_ID><<<dim3(16, ny), 256, NT * MOE_GU_SMEM_PER_T, st>>>(
            g.d, u.d, g.row_bytes, g.estride, y.gate_s.d, y.up_s.d, y.gate_s.row_bytes, route, NT, mode, hmap, side, x, h);
    else
        k_moe_gu_d<T_IQ4_XS, T_Q8R_ID><<<dim3(16, ny), 256, NT * MOE_GU_SMEM_PER_T, st>>>(
            g.d, u.d, g.row_bytes, g.estride, y.gate_s.d, y.up_s.d, y.gate_s.row_bytes, route, NT, mode, hmap, side, x, h);
}
void Engine::Impl::dn_d(cudaStream_t st, const Layer& y, bool hot_w, const MoeRoute* route, int NT, int mode,
                        const int* hmap, int side, const Q8& h, const float* ext, float* res, const float* inject,
                        float* part) {
    const DT& d = hot_w ? y.hot_d : y.down_e;
    if (g_moewi && NT > 1)
        k_moe_dn_dw<T_Q4_K, T_Q8R_ID><<<NE / 8, 256, NT * MOE_DN_SMEM_PER_T, st>>>(
            d.d, d.row_bytes, d.estride, y.down_s.d, y.down_s.row_bytes, route, NT, mode, hmap, side, h, ext, res, inject, part);
    else
        k_moe_dn_d<T_Q4_K, T_Q8R_ID><<<NE / 8, 256, NT * MOE_DN_SMEM_PER_T, st>>>(
            d.d, d.row_bytes, d.estride, y.down_s.d, y.down_s.row_bytes, route, NT, mode, hmap, side, h, ext, res, inject, part);
}

// routed experts of layer il on dev1, from x1_q/route1 into part1 (stream s1, current device dev1)
void Engine::Impl::remote_moe(int il) {
    Layer& y = L[il];
    if (cfg.moe_dedup == 1) {
        const int side = y.n_hot > 0 ? 2 : 0;
        gu_d(s1, y, false, route1, 1, 1, y.hmap1, side, x1_q, h1_q);
        dn_d(s1, y, false, route1, 1, 1, y.hmap1, side, h1_q, nullptr, nullptr, nullptr, part1);
        return;
    }
    k_moe_gateup2<T_IQ4_XS, T_Q8R_ID><<<dim3(16, NUSED), 256, 0, s1>>>(
        y.gate_e.d, y.up_e.d, y.gate_e.row_bytes, y.gate_e.estride, nullptr, nullptr, 0, route1, NUSED, x1_q, h1_q);
    k_moe_down2<T_Q4_K, T_Q8R_ID><<<NE / 8, 256, 0, s1>>>(y.down_e.d, y.down_e.row_bytes, y.down_e.estride, nullptr, 0,
                                                       route1, NUSED, h1_q, 1, nullptr, nullptr, nullptr, part1);
}

// the whole dev1 sequence for one token (flags mode)
void Engine::Impl::enqueue_dev1() {
    CK(cudaSetDevice(cfg.dev1));
    CK(cudaMemcpyAsync(step_dev1, step_host, 4, cudaMemcpyHostToDevice, s1));
    for (int il = 0; il < n_layer; ++il) {
        if (slot_of[il] < 0) continue;
        if (skp(SK_REMOTE)) break;
        XchSlot* slot = slots + slot_of[il];
        k_xrecv<<<1, 256, 0, s1>>>(slot, step_dev1, il, x1_q, route1, xerr);
        remote_moe(il);
        k_xreply<<<1, 256, 0, s1>>>(part1, slot, step_dev1, il, route1);
    }
    if (lms_ok() && !skp(SK_LM_HEAD)) {
        const int n1 = n_vocab - lms_r0;
        k_xrecv_v<<<1, 256, 0, s1>>>(lms_slot, step_dev1, LMS_IL, lms_x, lms_route, xerr, 1);
        gemvq<NE, T_Q6_K>(s1, lms_seg1(), lms_x, OutStore{lms_lg, 1.f});
        k_lms_topk<<<1, 1024, 0, s1>>>(lms_lg, n1, n1, lms_r0, lms_slot, step_dev1, LMS_IL, 1, lms_cnt);
    }
    CK(cudaSetDevice(cfg.dev0));
}

void Engine::Impl::enqueue(bool dump_layers) {
    CK(cudaMemcpyAsync(in_dev, in_host, 2 * NE * 4, cudaMemcpyHostToDevice, s0));
    CK(cudaMemcpyAsync(pos_dev, pos_host, 4, cudaMemcpyHostToDevice, s0));
    CK(cudaMemcpyAsync(step_dev0, step_host, 4, cudaMemcpyHostToDevice, s0));
    if (mtp_on) CK(cudaMemcpyAsync(tok_dev, tokin_host, 4, cudaMemcpyHostToDevice, s0));
    if (mtp_on && (g_mtpkvb == 2 || g_mtpkvb == 3) && !skp(SK_MTPKV)) {  // this position's MTP row beside the whole step
        mk_fork();
        mtp_prep_v(1, smk, tok_dev, nullptr, pos_dev, pos_dev, pos_k);
        mtp_kv_v(1, smk, mkb, pos_k);
        mk_end();
    }
    mark("start");
    bpf_nb = g_bpf_blocks;
    k_embed<<<NE / 256, 256, 0, s0>>>(in_dev, res);
    mark("embed");
    if (g_bpf) bpf(bpf_a, 0);
    for (int il = 0; il < n_layer; ++il) {
        Layer& y = L[il];
        const bool T_ = il == dbg_layer || dbg_layer == 1000;
        if (T_) tap("res_in", res, HCD);
        if (il == ple_layer && !skp(SK_PLE)) {
            if (T_) tap("ple_emb", in_dev + NE, NE);
            k_gemv_float<true><<<HCD / 8, 256, 0, s0>>>(y.ple_key.d, HCD, NE, in_dev + NE, pkey);
            k_gemv_float<true><<<NE / 8, 256, 0, s0>>>(y.ple_val.d, NE, NE, in_dev + NE, pval);
            k_ple_stats<<<1, 256, 0, s0>>>(pkey, pval, res, y.ple_nk.f(), y.ple_nq.f(), eps, pst);
            k_ple_apply<<<HCD / 256, 256, 0, s0>>>(pval, pst, y.ple_nc.f(), y.ple_conv.f(), ple_ring, res, pos_dev, eps);
            mark("ple");
            if (T_) tap("res_after_ple", res, HCD);
        }
        // ---- token mixer
        if (!skp(SK_HC)) hc_mix<T_Q8R_ID, T_Q6_K>(s0, y.hc_an, y.hc_adi, y.hc_aup, res, eps, part, rstd, lo_f, mixed, mixed_q);
        mark("hc_mix");
        if (T_) { tap("attn_lo", lo_f, 260); tap("attn_mixed", mixed, NE); }
        if (y.recur) {
            Segs sg; sg.n = 2;
            sg.s[0] = {y.qkvz.d, (int)y.qkvz.ne[1], y.qkvz.row_bytes, 0};
            sg.s[1] = {y.ba.d, (int)y.ba.ne[1], y.ba.row_bytes, 12288};
            if (!skp(SK_GDN_IN)) gemvq<NE, T_Q5_K, T_Q8R_ID>(s0, sg, mixed_q, OutStore{qkvz, 1.f});
            mark("gdn_in");
            if (g_bpf) bpf(bpf_b, il);
            if (T_) tap("qkvz", qkvz, 12288 + 64);
            float* S = gdn_S + (size_t)y.gdn_idx * 32 * 128 * 128;
            float* ring = gdn_ring + (size_t)y.gdn_idx * 4 * 8192;
            if (!skp(SK_GDN_CORE)) {
                if (g_gdnpf & 2) {
                    k_gdn_pf<<<dim3(32, 4), 128, 0, s0>>>(qkvz, qkvz + 12288, y.conv.f(), ring, y.dt.f(), y.a.f(), S, o,
                                                          pos_dev, eps, gdn_pcnt, qkvz + 8192, y.ssm_norm.f(), o_q);
                } else {
                    k_gdn<<<dim3(32, 4), 128, 0, s0>>>(qkvz, qkvz + 12288, y.conv.f(), ring, y.dt.f(), y.a.f(), S, o, pos_dev, eps);
                    k_gdn_post<<<32, 128, 0, s0>>>(o, qkvz + 8192, y.ssm_norm.f(), eps, o_q);
                }
            }
            mark("gdn_core");
            if (T_) tap("gdn_o", o, 4096);
            if (!skp(SK_GDN_OUT)) gemvq<4096, T_Q8R_ID>(s0, seg1(y.ssm_out), o_q, OutCombine{res, lo_f + 256});
            mark("gdn_out");
        } else {
            Segs sg; sg.n = 3;
            sg.s[0] = {y.wq.d, (int)y.wq.ne[1], y.wq.row_bytes, 0};
            sg.s[1] = {y.wk.d, (int)y.wk.ne[1], y.wk.row_bytes, 8192};
            sg.s[2] = {y.wv.d, (int)y.wv.ne[1], y.wv.row_bytes, 8704};
            if (!skp(SK_ATTN_IN)) gemvq<NE, T_Q8R_ID>(s0, sg, mixed_q, OutStore{qkv, 1.f});
            mark("attn_in");
            if (g_bpf) bpf(bpf_b, il);
            if (T_) tap("qkv", qkv, 9216);
            const KvL kvl = kv_at(y.attn_idx);
            if (!skp(SK_ATTN_CORE)) {
            l_qk_prep(18, qkv, y, qatt, kvl, pos_dev);
            {
                __half* rawl = idx_raw + (size_t)y.attn_idx * IDX_RAW_RING * 128;
                void* pooll = pool_at(y.attn_idx);
                k_gemv_bf16_gated<<<512 / 8, 256, 0, s0>>>((const __nv_bfloat16*)y.iq.d, 512, NE, mixed, qi_raw, pos_dev, QSA_TOPB);
                k_gemv_bf16_gated<<<128 / 8, 256, 0, s0>>>((const __nv_bfloat16*)y.ik.d, 128, NE, mixed, ki_raw, pos_dev, -1);
                l_idx_prep(5, qi_raw, ki_raw, y, pos_dev, rawl, pooll, qi);
                l_qsa_score((cfg.max_ctx / 4 + 127) / 128, qi, pooll, pos_dev, qsa_scores);
                k_qsa_topk<<<1, 1024, 0, s0>>>(qsa_scores, pos_dev, qsa_sel, qsa_nsel, qsa_on ? QSA_TOPB : 1 << 30);
                const int nv = (pos + 1) / 4;
                if (T_ && nv > QSA_TOPB) {
                    if (!cfg.pool16) tap("pool_last", (float*)pooll + (size_t)(nv - 1) * 128, 128);
                    tap("qi", qi, 512);
                    tap("scores", qsa_scores, nv);
                    tap("nsel", qsa_nsel, 1, true);
                    tap("sel", qsa_sel, QSA_SEL, true);
                }
            }
            l_attn_sel(dim3(2, ATT_NSPLIT), qatt, kvl, pos_dev, qsa_sel, qsa_nsel, pm, pl, po);
            k_attn_combine2<<<16, 256, 0, s0>>>(pm, pl, po, qkv, att_q);
            }  // !skp(SK_ATTN_CORE)
            mark("attn_core");
            if (!skp(SK_ATTN_OUT)) gemvq<4096, T_Q8R_ID>(s0, seg1(y.wo), att_q, OutCombine{res, lo_f + 256});
            mark("attn_out");
        }
        if (T_) tap("res_mid", res, HCD);
        // ---- MoE
        if (!skp(SK_HC)) hc_mix<T_Q8R_ID, T_Q6_K>(s0, y.hc_fn, y.hc_fdi, y.hc_fup, res, eps, part, rstd, lo_f, mixed, mixed_q);
        mark("hc_mix");
        if (T_) { tap("ffn_lo", lo_f, 260); tap("ffn_mixed", mixed, NE); }
        if (g_bpf) bpf(bpf_c, il);
        layer_moe(il);
        if (g_bpf) bpf(bpf_a, il + 1);
        if (T_) { tap("route", route, sizeof(MoeRoute) / 4); tap("res_out", res, HCD); }
        if (dump_layers) {
            CK(cudaStreamSynchronize(s0));
            size_t off = dumpbuf.size();
            dumpbuf.resize(off + HCD);
            CK(cudaMemcpy(dumpbuf.data() + off, res, HCD * 4, cudaMemcpyDeviceToHost));
        }
    }
    // ---- head
    if (!skp(SK_HEAD)) hc_mix<T_Q8R_ID, T_Q8R_ID>(s0, out_hc_norm, out_hc_down, out_hc_up, res, eps, part, rstd, lo_f, mixed, mixed_q);
    mark("head_mix");
    const bool lsk = lsk_ok() && !(lms_ok() && use_flags_now) && !skp(SK_LM_HEAD);
    if (!skp(SK_LM_HEAD)) {
        if (lms_ok() && use_flags_now) {
            k_xsend_v<<<1, 256, 0, s0>>>(mixed_q, route, lms_slot, step_dev0, LMS_IL, 1);
            gemvq<NE, T_Q6_K>(s0, lms_seg0(), mixed_q, OutStore{logits, 1.f});
            k_lms_merge<<<dim3((n_vocab - lms_r0 + 4095) / 4096, 1), 256, 0, s0>>>(lms_slot, step_dev0, LMS_IL, logits,
                                                                                   n_vocab, lms_r0, n_vocab, xerr);
        } else if (lsk) lsk_coarse(1, mixed_q, logits);
        else gemvq<NE, T_Q6_K>(s0, seg1(output), mixed_q, OutStore{logits, 1.f});
    }
    mark("lm_head");
    CK(cudaMemsetAsync(best, 0, 8, s0));
    if (lsk) lsk_fix(1, mixed_q, logits, g_lsk, best);
    else k_argmax<<<128, 256, 0, s0>>>(logits, n_vocab, best);
    if (lsk_scr && !samp_on && !lsk && !skp(SK_LM_HEAD)) lsk_probe(1, mixed_q, best);
    if (samp_on) sample_rows(logits, n_vocab, best, 1, pos_dev, 1, 0, nullptr);
    if (g_bpf) bpf_join();
    CK(cudaMemcpyAsync(best_host, best, 8, cudaMemcpyDeviceToHost, s0));
    mark("argmax");
    if (mtp_on) {  // MTP cache entry of this position: (h of the previous position, this token); then h <- this res
        if (!skp(SK_MTPKV) && g_mtpkvb != 2 && g_mtpkvb != 3) mtp_kv_row(tok_dev, mtp_hprev, pos_dev);
        mk_join();  // g_mtpkvb 2: the row read mtp_hprev before it changes
        CK(cudaMemcpyAsync(mtp_hprev, res, HCD * 4, cudaMemcpyDeviceToDevice, s0));
        mark("mtp_kv");
    }
}


// verbose: what a captured graph holds (kernels, of which look-ahead prefetch kernels; copies / memsets; other nodes)
static void graph_census(const char* what, cudaGraph_t g) {
    size_t nn = 0;
    if (cudaGraphGetNodes(g, nullptr, &nn) != cudaSuccess) { cudaGetLastError(); return; }
    std::vector<cudaGraphNode_t> ns(nn);
    if (cudaGraphGetNodes(g, ns.data(), &nn) != cudaSuccess) { cudaGetLastError(); return; }
    int nk = 0, nb = 0, nc = 0, no = 0;
    for (cudaGraphNode_t n : ns) {
        cudaGraphNodeType t;
        if (cudaGraphNodeGetType(n, &t) != cudaSuccess) { ++no; continue; }
        if (t == cudaGraphNodeTypeKernel) {
            ++nk;
            cudaKernelNodeParams kp;
            if (cudaGraphKernelNodeGetParams(n, &kp) == cudaSuccess && kp.func == (void*)k_l2_bulk) ++nb;
        } else if (t == cudaGraphNodeTypeMemcpy || t == cudaGraphNodeTypeMemset) ++nc;
        else ++no;
    }
    cudaGetLastError();
    fprintf(stderr, "[whizzfer] %s graph: %zu nodes: %d kernels (%d look-ahead prefetch), %d copies/memsets, %d other\n",
            what, nn, nk, nb, nc, no);
}

// time one launch sequence: captured REP times into a graph, replayed 3x, best time per repetition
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

static void ple_gemv_v(cudaStream_t st, int NT, const void* wk, const void* wv, const float* x, float* pkey, float* pval);
void Engine::Impl::bench_kernels() {
    CK(cudaSetDevice(cfg.dev0));
    auto rep = [](const char* n, double us, double mb) {
        fprintf(stderr, "  %-22s %8.2f us  %7.2f MB  %7.1f GB/s\n", n, us, mb, mb / us * 1e-3 * 1e3);
    };
    int il = 0; while (!L[il].recur || L[il].moe_dev != 0) ++il;
    Layer& y = L[il];
    auto mb = [](const DT& t) { return (double)t.row_bytes * t.ne[1] * (t.ne[2] > 1 ? 1 : 1) / 1e6; };
    fprintf(stderr, "kernel micro-benchmarks (layer %d):\n", il);
    rep("hc_down (8192->260)", time_us(s0, [&] { const int rows = (int)y.hc_adi.ne[1];
        k_hc_down<T_Q8R_ID><<<dim3(8, (rows + 31) / 32), 256, 0, s0>>>(y.hc_adi.d, rows, y.hc_adi.row_bytes, res, y.hc_an.f(), eps, part, rstd); }), mb(y.hc_adi));
    rep("hc_up2 (256->8192)", time_us(s0, [&] {
        k_hc_up2<T_Q6_K><<<NE / 32, 256, 0, s0>>>(y.hc_aup.d, y.hc_aup.row_bytes, part, 260, res, y.hc_an.f(), rstd, mixed, mixed_q, lo_f); }), mb(y.hc_aup));
    Segs sg; sg.n = 2;
    sg.s[0] = {y.qkvz.d, (int)y.qkvz.ne[1], y.qkvz.row_bytes, 0};
    sg.s[1] = {y.ba.d, (int)y.ba.ne[1], y.ba.row_bytes, 12288};
    rep("gdn_in Q5_K 2048->12352", time_us(s0, [&] { gemvq<NE, T_Q5_K, T_Q8R_ID>(s0, sg, mixed_q, OutStore{qkvz, 1.f}); }), mb(y.qkvz) + mb(y.ba));
    float* S = gdn_S + (size_t)y.gdn_idx * 32 * 128 * 128;
    float* ring = gdn_ring + (size_t)y.gdn_idx * 4 * 8192;
    rep("k_gdn", time_us(s0, [&] { k_gdn<<<dim3(32, 4), 128, 0, s0>>>(qkvz, qkvz + 12288, y.conv.f(), ring, y.dt.f(), y.a.f(), S, o, pos_dev, eps); }), 4.2);
    rep("k_gdn_post", time_us(s0, [&] { k_gdn_post<<<32, 128, 0, s0>>>(o, qkvz + 8192, y.ssm_norm.f(), eps, o_q); }), 0.05);
    rep("ssm_out Q8R 4096->2048", time_us(s0, [&] { gemvq<4096, T_Q8R_ID>(s0, seg1(y.ssm_out), o_q, OutCombine{res, lo_f + 256}); }), mb(y.ssm_out));
    rep("router F32", time_us(s0, [&] { router_dec((NEXP + 1 + 3) / 4, s0, y.router, y.sg, mixed, rlog, ticket, route); }), 2.1);
    rep("moe_gateup (8+1)", time_us(s0, [&] { k_moe_gateup2<T_IQ4_XS, T_Q8R_ID><<<dim3(16, NUSED + 1), 256, 0, s0>>>(
            y.gate_e.d, y.up_e.d, y.gate_e.row_bytes, y.gate_e.estride, y.gate_s.d, y.up_s.d, y.gate_s.row_bytes, route, NUSED, mixed_q, h_q); }),
        8 * 2 * 512 * y.gate_e.row_bytes / 1e6 + 2 * mb(y.gate_s));
    rep("moe_down (8+1)", time_us(s0, [&] { k_moe_down2<T_Q4_K, T_Q8R_ID><<<NE / 8, 256, 0, s0>>>(y.down_e.d, y.down_e.row_bytes, y.down_e.estride, y.down_s.d,
            y.down_s.row_bytes, route, NUSED, h_q, 3, nullptr, res, lo_f + 256, nullptr); }), 8 * 2048 * y.down_e.row_bytes / 1e6 + mb(y.down_s));
    rep("lm_head Q6_K", time_us(s0, [&] { gemvq<NE, T_Q6_K>(s0, seg1(output), mixed_q, OutStore{logits, 1.f}); }, 10), mb(output));
    int ia = 0; while (L[ia].recur) ++ia;
    Layer& ya = L[ia];
    Segs sa; sa.n = 3;
    sa.s[0] = {ya.wq.d, (int)ya.wq.ne[1], ya.wq.row_bytes, 0};
    sa.s[1] = {ya.wk.d, (int)ya.wk.ne[1], ya.wk.row_bytes, 8192};
    sa.s[2] = {ya.wv.d, (int)ya.wv.ne[1], ya.wv.row_bytes, 8704};
    rep("attn_in Q8R 2048->9216", time_us(s0, [&] { gemvq<NE, T_Q8R_ID>(s0, sa, mixed_q, OutStore{qkv, 1.f}); }), mb(ya.wq) + mb(ya.wk) + mb(ya.wv));
    const KvL kva = kv_at(ya.attn_idx);
    rep("qk_prep", time_us(s0, [&] { l_qk_prep(18, qkv, ya, qatt, kva, pos_dev); }), 0.04);
    if (!cfg.kv8)
        rep("attn (split)", time_us(s0, [&] { k_attn<<<dim3(2, ATT_NSPLIT), 256, 0, s0>>>(qatt, (const __half*)kva.k,
            (const __half*)kva.v, pos_dev, 1.f / 16.f, pm, pl, po); }), 0.0);
    rep("attn_combine2", time_us(s0, [&] { k_attn_combine2<<<16, 256, 0, s0>>>(pm, pl, po, qkv, att_q); }), 0.5);
    rep("attn_out Q8R 4096->2048", time_us(s0, [&] { gemvq<4096, T_Q8R_ID>(s0, seg1(ya.wo), att_q, OutCombine{res, lo_f + 256}); }), mb(ya.wo));
    rep("empty kernel", time_us(s0, [&] { k_embed<<<1, 32, 0, s0>>>(in_dev, ext); }), 0);
    rep("spin 1 us (timer step)", time_us(s0, [&] { k_spin<<<1, 32, 0, s0>>>(1000); }), 0);
    rep("spin 5 us", time_us(s0, [&] { k_spin<<<1, 32, 0, s0>>>(5000); }), 0);
    // decode GEMVs at 2 / 4 / 8 rows a warp (and the automatic choice), hot and cold
    {
        const int keep = g_gemv_rw;
        std::vector<int> gl; for (int i = 0; i < n_layer; ++i) if (L[i].recur) gl.push_back(i);
        for (int rw : {2, 4, 8, 0}) {
            g_gemv_rw = rw;
            char nm[64];
            snprintf(nm, sizeof nm, "RW%-2d gdn_in hot", rw);
            rep(nm, time_us(s0, [&] { gemvq<NE, T_Q5_K, T_Q8R_ID>(s0, sg, mixed_q, OutStore{qkvz, 1.f}); }), mb(y.qkvz) + mb(y.ba));
            int k = 0;
            snprintf(nm, sizeof nm, "RW%-2d gdn_in cold", rw);
            rep(nm, time_us(s0, [&] { Layer& z = L[gl[k++ % gl.size()]];
                Segs q; q.n = 2; q.s[0] = {z.qkvz.d, (int)z.qkvz.ne[1], z.qkvz.row_bytes, 0}; q.s[1] = {z.ba.d, (int)z.ba.ne[1], z.ba.row_bytes, 12288};
                gemvq<NE, T_Q5_K, T_Q8R_ID>(s0, q, mixed_q, OutStore{qkvz, 1.f}); }, 120), mb(y.qkvz) + mb(y.ba));
            snprintf(nm, sizeof nm, "RW%-2d ssm_out hot", rw);
            rep(nm, time_us(s0, [&] { gemvq<4096, T_Q8R_ID>(s0, seg1(y.ssm_out), o_q, OutCombine{res, lo_f + 256}); }), mb(y.ssm_out));
            k = 0;
            snprintf(nm, sizeof nm, "RW%-2d ssm_out cold", rw);
            rep(nm, time_us(s0, [&] { Layer& z = L[gl[k++ % gl.size()]]; gemvq<4096, T_Q8R_ID>(s0, seg1(z.ssm_out), o_q, OutCombine{res, lo_f + 256}); }, 120), mb(y.ssm_out));
            snprintf(nm, sizeof nm, "RW%-2d attn_in hot", rw);
            rep(nm, time_us(s0, [&] { gemvq<NE, T_Q8R_ID>(s0, sa, mixed_q, OutStore{qkv, 1.f}); }), mb(ya.wq) + mb(ya.wk) + mb(ya.wv));
            snprintf(nm, sizeof nm, "RW%-2d lm_head", rw);
            rep(nm, time_us(s0, [&] { gemvq<NE, T_Q6_K>(s0, seg1(output), mixed_q, OutStore{logits, 1.f}); }, 10), mb(output));
        }
        g_gemv_rw = keep;
    }
    // verify GEMVs of 1..8 tokens (k_gemvq_v, automatic rows a warp), hot and cold (gdn_in / ssm_out cycling through the
    // GDN layers); the PLE projections of 1..8 tokens (k_gemv_bf16_v)
    if (mtp_on) {
        float* qz = qkvz_v + (size_t)y.gdn_idx * NTV * 12352;
        std::vector<int> gl; for (int i = 0; i < n_layer; ++i) if (L[i].recur) gl.push_back(i);
        const Layer& yp = L[ple_layer];
        const int keepx = g_gemvx;
        for (int nt = 1; nt <= NTV; ++nt) for (int gx = 0; gx <= 1; ++gx) {
            g_gemvx = gx ? 7 : 0;
            char nm[64];
            snprintf(nm, sizeof nm, "NT%d x%d gdn_in hot", nt, gx);
            rep(nm, time_us(s0, [&] { gemvq_v<NE, T_Q5_K, T_Q8R_ID>(s0, sg, nt, mixed_qv, OutStoreV{qz, 12352, 1.f}); }), mb(y.qkvz) + mb(y.ba));
            int k = 0;
            snprintf(nm, sizeof nm, "NT%d x%d gdn_in cold", nt, gx);
            rep(nm, time_us(s0, [&] { Layer& z = L[gl[k++ % gl.size()]];
                Segs q; q.n = 2; q.s[0] = {z.qkvz.d, (int)z.qkvz.ne[1], z.qkvz.row_bytes, 0}; q.s[1] = {z.ba.d, (int)z.ba.ne[1], z.ba.row_bytes, 12288};
                gemvq_v<NE, T_Q5_K, T_Q8R_ID>(s0, q, nt, mixed_qv, OutStoreV{qz, 12352, 1.f}); }, 120), mb(y.qkvz) + mb(y.ba));
            snprintf(nm, sizeof nm, "NT%d x%d ssm_out hot", nt, gx);
            rep(nm, time_us(s0, [&] { gemvq_v<4096, T_Q8R_ID>(s0, seg1(y.ssm_out), nt, o_qv, OutCombineV{res_v, lo_fv + 256}); }), mb(y.ssm_out));
            k = 0;
            snprintf(nm, sizeof nm, "NT%d x%d ssm_out cold", nt, gx);
            rep(nm, time_us(s0, [&] { Layer& z = L[gl[k++ % gl.size()]]; gemvq_v<4096, T_Q8R_ID>(s0, seg1(z.ssm_out), nt, o_qv, OutCombineV{res_v, lo_fv + 256}); }, 120), mb(y.ssm_out));
            snprintf(nm, sizeof nm, "NT%d x%d attn_in hot", nt, gx);
            rep(nm, time_us(s0, [&] { gemvq_v<NE, T_Q8R_ID>(s0, sa, nt, mixed_qv, OutStoreV{qkv_v, 9216, 1.f}); }), mb(ya.wq) + mb(ya.wk) + mb(ya.wv));
            if (gx == 0) {
                snprintf(nm, sizeof nm, "NT%d ple key + value", nt);
                rep(nm, time_us(s0, [&] { ple_gemv_v(s0, nt, yp.ple_key.d, yp.ple_val.d, in_dev_v + NE, pkey_v, pval_v); }), mb(yp.ple_key) + mb(yp.ple_val));
            }
            if (nt == 1 || nt == 4 || nt == 8) {
                snprintf(nm, sizeof nm, "NT%d x%d lm_head", nt, gx);
                rep(nm, time_us(s0, [&] { gemvq_v<NE, T_Q6_K>(s0, seg1(output), nt, mixed_qv, OutStoreV{logits_v, n_vocab, 1.f}); }, 10), mb(output));
            }
        }
        // exactness of k_gemvq_vx against k_gemvq_v: random inputs, every rows-a-warp choice, 1..8 tokens, OutStoreV
        {
            std::vector<int8_t> rq((size_t)NTV * 4096);
            std::vector<float> rd((size_t)NTV * 4096 / 32), rs(rd.size());
            uint32_t sd = 12345;
            auto rnd = [&] { sd = sd * 1664525u + 1013904223u; return sd >> 8; };
            for (auto& v : rq) v = (int8_t)((int)(rnd() % 255) - 127);
            for (size_t i = 0; i < rd.size(); ++i) { rd[i] = 1e-3f + (rnd() % 1000) * 1e-5f; rs[i] = (rnd() % 2001 - 1000) * 1e-2f; }
            CK(cudaMemcpy(mixed_qv.q, rq.data(), (size_t)NTV * NE, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(mixed_qv.d, rd.data(), (size_t)NTV * NE / 32 * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(mixed_qv.s, rs.data(), (size_t)NTV * NE / 32 * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(o_qv.q, rq.data(), (size_t)NTV * 4096, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(o_qv.d, rd.data(), (size_t)NTV * 4096 / 32 * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(o_qv.s, rs.data(), (size_t)NTV * 4096 / 32 * 4, cudaMemcpyHostToDevice));
            std::vector<uint32_t> h0, h1;
            size_t bad = 0, tot = 0;
            auto cmp = [&](const char* what, int nt, int rwv, size_t n, auto&& launch) {
                h0.assign(n, 0); h1.assign(n, 1);
                for (int gx = 0; gx <= 1; ++gx) {
                    g_gemvx = gx ? 7 : 0;
                    CK(cudaMemsetAsync(logits_v, 0xff, n * 4, s0));
                    launch();
                    CK(cudaStreamSynchronize(s0));
                    CK(cudaMemcpy((gx ? h1 : h0).data(), logits_v, n * 4, cudaMemcpyDeviceToHost));
                }
                size_t nd = 0;
                for (size_t i = 0; i < n; ++i) nd += h0[i] != h1[i];
                bad += nd; tot += n;
                if (nd) fprintf(stderr, "  gemvx check %-8s NT%d RW%d: %zu of %zu values differ\n", what, nt, rwv, nd, n);
            };
            const int keeprw = g_gemv_rwv;
            for (int rwv : {2, 4, 8, 0})
                for (int nt = 1; nt <= NTV; ++nt) {
                    g_gemv_rwv = rwv;
                    cmp("gdn_in", nt, rwv, (size_t)nt * 12352, [&] { gemvq_v<NE, T_Q5_K, T_Q8R_ID>(s0, sg, nt, mixed_qv, OutStoreV{logits_v, 12352, 1.f}); });
                    cmp("ssm_out", nt, rwv, (size_t)nt * NE, [&] { gemvq_v<4096, T_Q8R_ID>(s0, seg1(y.ssm_out), nt, o_qv, OutStoreV{logits_v, NE, 1.f}); });
                    cmp("attn_in", nt, rwv, (size_t)nt * 9216, [&] { gemvq_v<NE, T_Q8R_ID>(s0, sa, nt, mixed_qv, OutStoreV{logits_v, 9216, 1.f}); });
                    cmp("mtp_eh", nt, rwv, (size_t)nt * NE, [&] { gemvq_v<4096, T_Q5_K>(s0, seg1(m_eh), nt, o_qv, OutStoreV{logits_v, NE, 1.f}); });
                    if (rwv == 0 && (nt == 1 || nt == 4 || nt == 8))
                        cmp("lm_head", nt, rwv, (size_t)nt * n_vocab, [&] { gemvq_v<NE, T_Q6_K>(s0, seg1(output), nt, mixed_qv, OutStoreV{logits_v, n_vocab, 1.f}); });
                }
            g_gemv_rwv = keeprw;
            fprintf(stderr, "gemvx check: %zu of %zu values differ from k_gemvq_v\n", bad, tot);
        }
        g_gemvx = keepx;
        // a draft row (MTP layer + the draft head's rows + argmax), hot (repeated) and cold (after the LM head's
        // 417 MB); its MTP layer and its head part alone; an MTP cache row
        {
            auto flush = [&] { gemvq<NE, T_Q6_K>(s0, seg1(output), mixed_q, OutStore{logits, 1.f}); };
            const double f = time_us(s0, flush, 10);
            rep("draft row hot", time_us(s0, [&] { mtp_draft_row(0, 3); }, 20), 0);
            rep("draft row cold", time_us(s0, [&] { flush(); mtp_draft_row(0, 3); }, 10) - f, 0);
            rep("draft layer hot", time_us(s0, [&] { mtp_draft_row(0, 1); }, 20), 0);
            rep("draft layer cold", time_us(s0, [&] { flush(); mtp_draft_row(0, 1); }, 10) - f, 0);
            rep("draft head part", time_us(s0, [&] { mtp_draft_row(0, 2); }, 20), 0);
            if (dsk_bits) {  // the same without the sketch (the listed Q6_K rows)
                uint32_t* keep = dsk_bits;
                dsk_bits = nullptr;
                rep("draft head part, no sketch", time_us(s0, [&] { mtp_draft_row(0, 2); }, 20), 0);
                rep("draft row cold, no sketch", time_us(s0, [&] { flush(); mtp_draft_row(0, 3); }, 10) - f, 0);
                dsk_bits = keep;
            }
            rep("mtp kv row hot", time_us(s0, [&] { mtp_kv_row(toks_v, mtp_hprev, toks_v + 8); }, 20), 0);
            rep("mtp kv row cold", time_us(s0, [&] { flush(); mtp_kv_row(toks_v, mtp_hprev, toks_v + 8); }, 10) - f, 0);
        }
    }
    // hc mixing pairs as the steps run them (k_hc_*_pf for 1 token, k_hc_*_pfv for 2..8): hot = the same layer's
    // weights (L2-resident), cold = cycling through every layer's FFN-side mixing weights
    for (int nt = 1; nt <= (mtp_on ? NTV : 1); ++nt) {
        float* r_ = nt == 1 ? res : res_v; float* p_ = nt == 1 ? part : part_v; float* rs_ = nt == 1 ? rstd : rstd_v;
        float* lf_ = nt == 1 ? lo_f : lo_fv; float* mx_ = nt == 1 ? mixed : mixed_v; const Q8 mq_ = nt == 1 ? mixed_q : mixed_qv;
        char nm[64];
        snprintf(nm, sizeof nm, "hc pair hot  NT %d", nt);
        rep(nm, time_us(s0, [&] { hc_mix_n<T_Q8R_ID, T_Q6_K>(s0, y.hc_fn, y.hc_fdi, y.hc_fup, r_, eps, p_, rs_, lf_, mx_, mq_, nt); }),
            mb(y.hc_fdi) + mb(y.hc_fup));
        int k = 0;
        snprintf(nm, sizeof nm, "hc pair cold NT %d", nt);
        rep(nm, time_us(s0, [&] { Layer& z = L[k++ % n_layer];
            hc_mix_n<T_Q8R_ID, T_Q6_K>(s0, z.hc_fn, z.hc_fdi, z.hc_fup, r_, eps, p_, rs_, lf_, mx_, mq_, nt); }, 120),
            mb(y.hc_fdi) + mb(y.hc_fup));
    }
    // streaming reads of the input projection's weights (k_l2_touch, 16-byte loads, results discarded): the rates a
    // plain read kernel gets from the L2 (hot: the same 17 MB each launch) and from DRAM (cold: cycling the GDN layers)
    {
        unsigned int* sink = (unsigned int*)dmalloc(64);
        int sms = 0;
        CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, cfg.dev0));
        auto lst = [](const Layer& z) {
            PfList q{}; q.p[0] = z.qkvz.d; q.n[0] = (unsigned int)((size_t)z.qkvz.row_bytes * z.qkvz.ne[1]); q.cnt = 1; return q; };
        std::vector<int> gl; for (int i = 0; i < n_layer; ++i) if (L[i].recur) gl.push_back(i);
        for (int gm : {2, 4, 8}) {
            char nm[64];
            snprintf(nm, sizeof nm, "read hot  grid %dx SMs", gm);
            const PfList q = lst(y);
            rep(nm, time_us(s0, [&] { k_l2_touch<<<gm * sms, 256, 0, s0>>>(q, sink); }), mb(y.qkvz));
            int k = 0;
            snprintf(nm, sizeof nm, "read cold grid %dx SMs", gm);
            rep(nm, time_us(s0, [&] { k_l2_touch<<<gm * sms, 256, 0, s0>>>(lst(L[gl[k++ % gl.size()]]), sink); }, 120), mb(y.qkvz));
        }
        // GEMVs whose whole weights were prefetched (k_l2_bulk) 40 us earlier: launch the prefetch, spin 40 us, run
        // the GEMV; minus the same without the GEMV. Hot ~ prefetch complete; cold ~ the prefetch did not help.
        auto pre = [&](std::initializer_list<const DT*> ts) {
            PfList q{};
            for (const DT* t : ts) { q.p[q.cnt] = t->d; q.n[q.cnt] = (unsigned int)((size_t)t->row_bytes * t->ne[1]); ++q.cnt; }
            k_l2_bulk<<<1, 32, 0, s0>>>(q, 0u);
            k_spin<<<1, 32, 0, s0>>>(40000);
        };
        int k = 0;
        const double g1 = time_us(s0, [&] { Layer& z = L[gl[k++ % gl.size()]]; pre({&z.qkvz, &z.ba});
            Segs q; q.n = 2; q.s[0] = {z.qkvz.d, (int)z.qkvz.ne[1], z.qkvz.row_bytes, 0}; q.s[1] = {z.ba.d, (int)z.ba.ne[1], z.ba.row_bytes, 12288};
            gemvq<NE, T_Q5_K, T_Q8R_ID>(s0, q, mixed_q, OutStore{qkvz, 1.f}); }, 120);
        k = 0;
        const double g0 = time_us(s0, [&] { Layer& z = L[gl[k++ % gl.size()]]; pre({&z.qkvz, &z.ba}); }, 120);
        rep("PREF gdn_in (40 us ahead)", g1 - g0, mb(y.qkvz) + mb(y.ba));
        k = 0;
        const double s1_ = time_us(s0, [&] { Layer& z = L[gl[k++ % gl.size()]]; pre({&z.ssm_out});
            gemvq<4096, T_Q8R_ID>(s0, seg1(z.ssm_out), o_q, OutCombine{res, lo_f + 256}); }, 120);
        k = 0;
        const double s0_ = time_us(s0, [&] { Layer& z = L[gl[k++ % gl.size()]]; pre({&z.ssm_out}); }, 120);
        rep("PREF ssm_out (40 us ahead)", s1_ - s0_, mb(y.ssm_out));
        rep("spin 40 us + bulk launch", g0, 0);
        // the look-ahead prefetch as the steps fork it (side stream, nb one-warp blocks) of a cold gdn_in while s0
        // spins D us, then gdn_in on s0 (joined after): gdn_in's time after a D us head start, vs the same without
        // the prefetch; and the bulk kernel alone (its issue time)
        if (spf) {
            auto fork_bulk = [&](const Layer& z, int nb) {
                PfList q{}; q.p[0] = z.qkvz.d; q.n[0] = (unsigned int)((size_t)z.qkvz.row_bytes * z.qkvz.ne[1]);
                q.p[1] = z.ba.d; q.n[1] = (unsigned int)((size_t)z.ba.row_bytes * z.ba.ne[1]); q.cnt = 2;
                CK(cudaEventRecord(ev_pf, s0)); CK(cudaStreamWaitEvent(spf, ev_pf, 0));
                k_l2_bulk<<<nb, 32, 0, spf>>>(q, 0u);
            };
            auto join = [&] { CK(cudaEventRecord(ev_pfj, spf)); CK(cudaStreamWaitEvent(s0, ev_pfj, 0)); };
            auto gdn = [&](const Layer& z) {
                Segs q; q.n = 2; q.s[0] = {z.qkvz.d, (int)z.qkvz.ne[1], z.qkvz.row_bytes, 0}; q.s[1] = {z.ba.d, (int)z.ba.ne[1], z.ba.row_bytes, 12288};
                gemvq<NE, T_Q5_K, T_Q8R_ID>(s0, q, mixed_q, OutStore{qkvz, 1.f});
            };
            for (int D : {0, 10, 20, 30}) {
                char nm[64];
                k = 0;
                const double base = time_us(s0, [&] { if (D) k_spin<<<1, 32, 0, s0>>>(D * 1000); }, 120);
                k = 0;
                const double nopf = time_us(s0, [&] { Layer& z = L[gl[k++ % gl.size()]]; if (D) k_spin<<<1, 32, 0, s0>>>(D * 1000); gdn(z); }, 120);
                snprintf(nm, sizeof nm, "D%-2d gdn_in no prefetch", D);
                rep(nm, nopf - base, mb(y.qkvz) + mb(y.ba));
                for (int nb : {1, 4, 8, 16}) {
                    k = 0;
                    const double t = time_us(s0, [&] { Layer& z = L[gl[k++ % gl.size()]]; fork_bulk(z, nb);
                        if (D) k_spin<<<1, 32, 0, s0>>>(D * 1000); gdn(z); join(); }, 120);
                    snprintf(nm, sizeof nm, "D%-2d gdn_in bulk %2d blk", D, nb);
                    rep(nm, t - base, mb(y.qkvz) + mb(y.ba));
                }
            }
            for (int nb : {1, 2, 4, 8, 16, 32}) {
                char nm[64];
                k = 0;
                snprintf(nm, sizeof nm, "bulk %2d blk alone", nb);
                rep(nm, time_us(s0, [&] { Layer& z = L[gl[k++ % gl.size()]]; fork_bulk(z, nb); join(); }, 120), mb(y.qkvz) + mb(y.ba));
            }
        }
    }
    // cold-cache versions: cycle through every layer's weights (far more than the L2)
    {
        std::vector<int> gl; for (int i = 0; i < n_layer; ++i) if (L[i].recur) gl.push_back(i);
        int k = 0;
        rep("COLD gdn_in (all GDN layers)", time_us(s0, [&] { Layer& z = L[gl[k++ % gl.size()]];
            Segs q; q.n = 2; q.s[0] = {z.qkvz.d, (int)z.qkvz.ne[1], z.qkvz.row_bytes, 0}; q.s[1] = {z.ba.d, (int)z.ba.ne[1], z.ba.row_bytes, 12288};
            gemvq<NE, T_Q5_K, T_Q8R_ID>(s0, q, mixed_q, OutStore{qkvz, 1.f}); }, 120), mb(y.qkvz) + mb(y.ba));
        k = 0;
        rep("COLD ssm_out", time_us(s0, [&] { Layer& z = L[gl[k++ % gl.size()]]; gemvq<4096, T_Q8R_ID>(s0, seg1(z.ssm_out), o_q, OutCombine{res, lo_f + 256}); }, 120), mb(y.ssm_out));
        k = 0;
        rep("COLD hc_down", time_us(s0, [&] { Layer& z = L[k++ % n_layer]; const int rows = (int)z.hc_adi.ne[1];
            k_hc_down<T_Q8R_ID><<<dim3(8, (rows + 31) / 32), 256, 0, s0>>>(z.hc_adi.d, rows, z.hc_adi.row_bytes, res, z.hc_an.f(), eps, part, rstd); }, 120), mb(y.hc_adi));
        k = 0;
        rep("COLD hc_up2", time_us(s0, [&] { Layer& z = L[k++ % n_layer];
            k_hc_up2<T_Q6_K><<<NE / 32, 256, 0, s0>>>(z.hc_aup.d, z.hc_aup.row_bytes, part, 260, res, z.hc_an.f(), rstd, mixed, mixed_q, lo_f); }, 120), mb(y.hc_aup));
        k = 0;
        rep("COLD router", time_us(s0, [&] { Layer& z = L[k++ % n_layer];
            router_dec((NEXP + 1 + 3) / 4, s0, z.router, z.sg, mixed, rlog, ticket, route); }, 120), 2.1);
        std::vector<int> ll; for (int i = 0; i < n_layer; ++i) if (L[i].moe_dev == 0) ll.push_back(i);
        k = 0;
        rep("COLD moe_gateup", time_us(s0, [&] { Layer& z = L[ll[k++ % ll.size()]];
            k_moe_gateup2<T_IQ4_XS, T_Q8R_ID><<<dim3(16, NUSED + 1), 256, 0, s0>>>(z.gate_e.d, z.up_e.d, z.gate_e.row_bytes, z.gate_e.estride,
                z.gate_s.d, z.up_s.d, z.gate_s.row_bytes, route, NUSED, mixed_q, h_q); }, 120), 8 * 2 * 512 * y.gate_e.row_bytes / 1e6 + 2 * mb(y.gate_s));
        k = 0;
        rep("COLD moe_down", time_us(s0, [&] { Layer& z = L[ll[k++ % ll.size()]];
            k_moe_down2<T_Q4_K, T_Q8R_ID><<<NE / 8, 256, 0, s0>>>(z.down_e.d, z.down_e.row_bytes, z.down_e.estride, z.down_s.d,
                z.down_s.row_bytes, route, NUSED, h_q, 3, nullptr, res, lo_f + 256, nullptr); }, 120), 8 * 2048 * y.down_e.row_bytes / 1e6 + mb(y.down_s));
    }

}
void Engine::bench_kernels() { p_->bench_kernels(); }


// ------------------------------------------------------------------ chunked prefill
void Engine::Impl::alloc_prefill() {
    size_t T = (size_t)std::max(1, std::min(TMAX, cfg.prefill_chunk));  // smaller chunks: smaller buffers
    if (max_slots > 1 && T < (size_t)Q4_MAX_BATCH) T = (size_t)Q4_MAX_BATCH;
    pb_T = (int)T;
    CK(cudaSetDevice(cfg.dev0));
    auto f = [](size_t n) { return (float*)dmalloc(n * 4); };
    auto q8b = [](size_t rows, size_t K) { Q8B q; q.q = (int8_t*)dmalloc(rows * K); q.d = (float*)dmalloc(rows * K / 32 * 4); q.s = (float*)dmalloc(rows * K / 32 * 4); return q; };
    pb.emb = f(T * NE); pb.ple = f(T * NE); pb.res = f(T * HCD); pb.rstd = f(T * 4); pb.part = f(8 * T * 260);
    pb.lo = f(T * 260); pb.mixed = f(T * NE); pb.qkvz = f(T * 12352); pb.conv = f(T * 8192); pb.qn = f(T * 2048);
    pb.kn = f(T * 2048); pb.gb = f(T * 64); pb.o = f(T * 4096); pb.qkv = f(T * 9216); pb.qatt = f(T * 4096);
    pb.att = f(T * 4096); pb.rlog = f(T * 260); pb.wts = f(T * 8); pb.sg = f(T); pb.hp = f(T * 8 * FFE);
    pb.yp = f(T * 8 * NE); pb.hsh = f(T * FFE); pb.ysh = f(T * NE); pb.ext = f(T * NE); pb.pkey = f(T * HCD);
    pb.pval = f(T * NE); pb.pst = f(T * 8); pb.nrm = f(T * HCD);
    pb.ids = (int*)dmalloc(T * 8 * 4); pb.counts = (int*)dmalloc(256 * 4); pb.offs = (int*)dmalloc(256 * 4);
    pb.fill = (int*)dmalloc(256 * 4); pb.list = (int*)dmalloc(T * 8 * 4); pb.ilist = (int*)dmalloc(T * 4);
    pb.icount = (int*)dmalloc(16); pb.ioffs = (int*)dmalloc(16);
    pb.gu = f(T * 8 * 1024); pb.gush = f(T * 1024);
    pb.work = (int*)dmalloc((T * 8 / 32 + 256) * 4); pb.nwork = (int*)dmalloc(16);
    pb.xnq = q8b(T, HCD); pb.loq = q8b(T, 256); pb.lo_raw = f(T * 260); pb.hgate = f(T * HCD);
    pb.qib_raw = f(T * 512); pb.kib_raw = f(T * 128); pb.qib = f(T * 512);
    pb.scores = f(std::min<size_t>(T, QSA_SCORE_TILE) * (size_t)(cfg.max_ctx / 4 + 1)); pb.sel = (int*)dmalloc(T * QSA_SEL * 4); pb.nsel = (int*)dmalloc(T * 4);
    pb.mq = q8b(T, NE); pb.oq = q8b(T, 4096); pb.aq = q8b(T, 4096); pb.hq = q8b(T * 8, FFE); pb.hshq = q8b(T, FFE);
    if (has_dev1 && n_remote > 0) {
        CK(cudaSetDevice(cfg.dev1));
        pb.x1 = q8b(T, NE); pb.ids1 = (int*)dmalloc(T * 8 * 4); pb.counts1 = (int*)dmalloc(256 * 4);
        pb.offs1 = (int*)dmalloc(256 * 4); pb.fill1 = (int*)dmalloc(256 * 4); pb.list1 = (int*)dmalloc(T * 8 * 4);
        pb.gu1 = f(T * 8 * 1024);
        pb.work1 = (int*)dmalloc((T * 8 / 32 + 256) * 4); pb.nwork1 = (int*)dmalloc(16);
        pb.wts1 = f(T * 8); pb.hp1 = f(T * 8 * FFE); pb.yp1 = f(T * 8 * NE); pb.part1 = f(T * NE); pb.hq1 = q8b(T * 8, FFE);
    }
    CK(cudaSetDevice(cfg.dev0));
    CK(cudaHostAlloc(&pb.in_host, T * 2 * NE * 4, cudaHostAllocPortable));
    if (has_dev1 && n_remote > 0) {
        CK(cudaHostAlloc(&pb.xh, T * (NE + 128 * 4 + 64), cudaHostAllocPortable));
        CK(cudaHostAlloc(&pb.parth, T * NE * 4, cudaHostAllocPortable));
        CK(cudaSetDevice(cfg.dev1)); CK(cudaDeviceSynchronize());
    }
    CK(cudaSetDevice(cfg.dev0)); CK(cudaDeviceSynchronize());
    pb_ready = true;
}

template <int K, int TT, int T0, int T1 = T0, int T2 = T0, class Out>
static void gemmq(cudaStream_t st, const Segs& sg, int T, const Q8B& in, Out out) {
    int rows = 0;
    for (int i = 0; i < sg.n; ++i) rows += sg.s[i].rows;
    k_gemm_q<K, TT, T0, T1, T2, Out><<<dim3((T + TT - 1) / TT, (rows + GemmB<TT>::ROWS - 1) / GemmB<TT>::ROWS), 256, 0, st>>>(sg, rows, T, in, out);
}
template <int K, int BN, int T0, int T1 = T0, int T2 = T0, class Out>
static void mmq(cudaStream_t st, const Segs& sg, int T, const Q8B& in, Out out) {
    int rows = 0;
    for (int i = 0; i < sg.n; ++i) rows += sg.s[i].rows;
    k_mmq<K, BN, T0, T1, T2, false, Out><<<dim3((T + BN - 1) / BN, (rows + 63) / 64), 128, 0, st>>>(
        sg, rows, T, in, out, nullptr, nullptr, nullptr, 0, 0, nullptr, 0);
}
// grouped (per-expert pair lists): yp[pair][ld]. With a work list (from k_scan_work) only real tiles are launched:
// max_items = total_pairs / BN + n_exp.
template <int K, int BN, int T0>
static void mmq_g(cudaStream_t st, const Segs& sg, int max_pairs, int n_exp, const Q8B& in, const int* counts, const int* offs,
                  const int* list, int shift, size_t estride, float* yp, int ld, const int* work = nullptr,
                  const int* nwork = nullptr, int max_items = 0) {
    int rows = 0;
    for (int i = 0; i < sg.n; ++i) rows += sg.s[i].rows;
    if (work) {
        k_mmq<K, BN, T0, T0, T0, true, OutNone><<<dim3(max_items, (rows + 63) / 64, 1), 128, 0, st>>>(
            sg, rows, 0, in, OutNone{}, counts, offs, list, shift, estride, yp, ld, work, nwork);
        return;
    }
    k_mmq<K, BN, T0, T0, T0, true, OutNone><<<dim3((max_pairs + BN - 1) / BN, (rows + 63) / 64, n_exp), 128, 0, st>>>(
        sg, rows, 0, in, OutNone{}, counts, offs, list, shift, estride, yp, ld);
}
static Segs seg2(const DT& a, const DT& b) {
    Segs s; s.n = 2;
    s.s[0] = {a.d, (int)a.ne[1], a.row_bytes, 0};
    s.s[1] = {b.d, (int)b.ne[1], b.row_bytes, (int)a.ne[1]};
    return s;
}

template <int TD, int TU>
static void hc_mix_b(cudaStream_t st, const DT& norm, const DT& down, const DT& up, float* res, float eps, int T,
                     Engine::Impl::PB& pb) {
    const int rows = (int)down.ne[1];
    k_rstd_b<<<T, 128, 0, st>>>(res, eps, pb.rstd);
    if (getenv("WHIZZFER_DP4A") == nullptr) {  // tensor cores: quantize xn once, two GEMMs, then the mix
        k_hc_xn_b<<<dim3(HCD / 32 / 8, T), 256, 0, st>>>(res, norm.f(), pb.rstd, pb.xnq);
        mmq<HCD, 64, TD>(st, seg1(down), T, pb.xnq, OutStoreB{pb.lo_raw, rows});
        k_hc_lo_b<<<T, 256, 0, st>>>(pb.lo_raw, rows, pb.lo, pb.loq);
        mmq<256, 64, TU>(st, seg1(up), T, pb.loq, OutStoreB{pb.hgate, HCD});
        k_hc_mix_b<<<dim3(NE / 256, T), 256, 0, st>>>(pb.hgate, res, norm.f(), pb.rstd, pb.mixed, pb.mq);
        return;
    }
    k_hc_down_b<TD><<<dim3((T + 7) / 8, (rows + 31) / 32, 8), 256, 0, st>>>(down.d, rows, down.row_bytes, res, norm.f(), pb.rstd, T, pb.part);
    k_hc_up_b<TU><<<dim3((T + 7) / 8, NE / 32), 256, 0, st>>>(up.d, up.row_bytes, pb.part, rows, res, norm.f(), pb.rstd, T, pb.mixed, pb.mq, pb.lo);
}

// deferred commit: the last verify pass's accepted drafts into the GDN states now (before a plain step or a prompt,
// which read the states without replaying them); pos_dev still holds that pass's position
bool Engine::Impl::gdncd_on() const { return g_gdncd && g_gdnv3 && g_gdnv2; }

void Engine::Impl::gdn_flush() {
    if (!gdn_pend_host) return;
    CK(cudaSetDevice(cfg.dev0));
    k_gdn_commit<<<dim3(32, 4, n_gdn), 128, 0, s0>>>(gdn_S, gdn_ring, qkvz_v, kvs_v, gdn_pend, pos_dev);
    CK(cudaMemsetAsync(gdn_pend, 0, 4, s0));
    gdn_pend_host = 0;
}

int Engine::Impl::prefill_chunk(const int* toks, int T, const float* emb, const int* emb_row) {
    return prefill_chunk_slot(0, toks, T, true, true, emb, emb_row);
}

int Engine::Impl::prefill_chunk_slot(int slot, const int* toks, int T, bool compute_logits, bool claim_mtp,
                                     const float* emb, const int* emb_row) {
    if (!pb_ready) alloc_prefill();
    if (T > pb_T) throw std::runtime_error("prefill chunk larger than the prefill buffers");
    slot = std::max(0, std::min(max_slots - 1, slot));
    CK(cudaSetDevice(cfg.dev0));
    if (slot == 0) gdn_flush();
    if (dump) dumpbuf.clear();
    SlotState& st = slot_st[slot];
    if (slot == 0) {
        // Keep slot_st[0] aligned with legacy single-stream pos / hist
        st.pos = pos;
        st.hist = hist;
    }
    const int pos0 = st.pos;
    // host inputs: embeddings and n-gram rows using this slot's history
    for (int t = 0; t < T; ++t) {
        const size_t hn = st.hist.size();
        prepare_row(toks[t], hn >= 1 ? st.hist[hn - 1] : -1, hn >= 2 ? st.hist[hn - 2] : -1,
                    pb.in_host + (size_t)t * 2 * NE);
        st.hist.push_back(toks[t]);
        if (emb_row && emb_row[t] >= 0) memcpy(pb.in_host + (size_t)t * 2 * NE, emb + (size_t)emb_row[t] * NE, NE * 4);
    }
    CK(cudaMemcpy2DAsync(pb.emb, NE * 4, pb.in_host, 2 * NE * 4, NE * 4, T, cudaMemcpyHostToDevice, s0));
    CK(cudaMemcpy2DAsync(pb.ple, NE * 4, pb.in_host + NE, 2 * NE * 4, NE * 4, T, cudaMemcpyHostToDevice, s0));
    mark("p_start");
    k_embed_b<<<dim3(NE / 256, T), 256, 0, s0>>>(pb.emb, T, pb.res);
    k_iota<<<(T + 255) / 256, 256, 0, s0>>>(pb.ilist, pb.icount, pb.ioffs, T);
    for (int il = 0; il < n_layer; ++il) {
        Layer& y = L[il];
        if (il == ple_layer) {
            k_gemm_bf16_b<<<dim3((T + 3) / 4, HCD / 8), 256, 0, s0>>>((const __nv_bfloat16*)y.ple_key.d, HCD, pb.ple, T, pb.pkey);
            k_gemm_bf16_b<<<dim3((T + 3) / 4, NE / 8), 256, 0, s0>>>((const __nv_bfloat16*)y.ple_val.d, NE, pb.ple, T, pb.pval);
            k_ple_stats_b<<<T, 256, 0, s0>>>(pb.pkey, pb.pval, pb.res, y.ple_nk.f(), y.ple_nq.f(), eps, pb.pst);
            k_ple_apply_b<<<HCD / 256, 256, 0, s0>>>(pb.pval, pb.pst, y.ple_nc.f(), y.ple_conv.f(), ple_ring_at(slot), pb.nrm, pb.res, pos0, T, eps);
            mark("p_ple");
        }
        mark("p_misc");
        hc_mix_b<T_Q8R_ID, T_Q6_K>(s0, y.hc_an, y.hc_adi, y.hc_aup, pb.res, eps, T, pb);
        mark("p_hcmix");
        if (y.recur) {
            Segs sg; sg.n = 2;
            sg.s[0] = {y.qkvz.d, (int)y.qkvz.ne[1], y.qkvz.row_bytes, 0};
            sg.s[1] = {y.ba.d, (int)y.ba.ne[1], y.ba.row_bytes, 12288};
            if (use_mmq) mmq<NE, 64, T_Q5_K, T_Q8R_ID>(s0, sg, T, pb.mq, OutStoreB{pb.qkvz, 12352});
            else gemmq<NE, 16, T_Q5_K, T_Q8R_ID>(s0, sg, T, pb.mq, OutStoreB{pb.qkvz, 12352});
            mark("p_gdn_in");
            float* S = gdn_S_at(slot, y.gdn_idx);
            float* ring = gdn_ring_at(slot, y.gdn_idx);
            k_gdn_conv_b<<<8192 / 256, 256, 0, s0>>>(pb.qkvz, y.conv.f(), ring, pos0, T, pb.conv);
            k_gdn_prep_b<<<T, 256, 0, s0>>>(pb.conv, pb.qkvz, y.dt.f(), y.a.f(), eps, pb.qn, pb.kn, pb.gb);
            mark("p_gdn_conv");
            k_gdn_seq<<<dim3(32, 4), 128, 0, s0>>>(pb.qn, pb.kn, pb.conv, pb.gb, S, T, pb.o);
            mark("p_gdn_seq");
            k_gdn_post_b<<<dim3(T, 32), 128, 0, s0>>>(pb.o, pb.qkvz, y.ssm_norm.f(), eps, pb.oq);
            mark("p_gdn_post");
            if (use_mmq) mmq<4096, 64, T_Q8R_ID>(s0, seg1(y.ssm_out), T, pb.oq, OutCombineB{pb.res, pb.lo});
            else gemmq<4096, 8, T_Q8R_ID>(s0, seg1(y.ssm_out), T, pb.oq, OutCombineB{pb.res, pb.lo});
            mark("p_gdn_out");
        } else {
            Segs sg; sg.n = 3;
            sg.s[0] = {y.wq.d, (int)y.wq.ne[1], y.wq.row_bytes, 0};
            sg.s[1] = {y.wk.d, (int)y.wk.ne[1], y.wk.row_bytes, 8192};
            sg.s[2] = {y.wv.d, (int)y.wv.ne[1], y.wv.row_bytes, 8704};
            if (use_mmq) mmq<NE, 64, T_Q8R_ID>(s0, sg, T, pb.mq, OutStoreB{pb.qkv, 9216});
            else gemmq<NE, 16, T_Q8R_ID>(s0, sg, T, pb.mq, OutStoreB{pb.qkv, 9216});
            mark("p_attn_in");
            const KvL kvl = kv_at_slot(slot, y.attn_idx);
            l_qk_prep_b(T, pb.qkv, y, pb.qatt, kvl, pos0);
            {
                __half* rawl = idx_raw_at(slot, y.attn_idx);
                void* pooll = pool_at_slot(slot, y.attn_idx);
                const int ld = cfg.max_ctx / 4 + 1;
                const bool any_sel = qsa_on && (pos0 + T) / 4 > QSA_TOPB;
                k_gemm_bf16_b<<<dim3((T + 3) / 4, 128 / 8), 256, 0, s0>>>((const __nv_bfloat16*)y.ik.d, 128, pb.mixed, T, pb.kib_raw);
                if (any_sel) k_gemm_bf16_b<<<dim3((T + 3) / 4, 512 / 8), 256, 0, s0>>>((const __nv_bfloat16*)y.iq.d, 512, pb.mixed, T, pb.qib_raw);
                k_idx_prep_b<<<dim3(T, any_sel ? 5 : 5), 128, 0, s0>>>(pb.qib_raw, pb.kib_raw, y.iqn.f(), pos0, rope_base, n_rot, rawl, pb.qib);
                const int b_first = pos0 / 4, b_end = (pos0 + T) / 4;  // blocks whose last member (4b+3) is in the chunk
                if (b_end > b_first) l_idx_pool_b(b_end - b_first, rawl, y, b_first, pooll);
                if (any_sel) {
                    for (int t0 = 0; t0 < T; t0 += QSA_SCORE_TILE) {
                        const int tc = std::min(QSA_SCORE_TILE, T - t0);
                        l_qsa_score_b(dim3(((pos0 + t0 + tc) / 4 + 127) / 128, tc),
                                      pb.qib + (size_t)t0 * 512, pooll, pos0 + t0, ld, pb.scores);
                        k_qsa_topk_b<<<tc, 1024, 0, s0>>>(pb.scores, pos0 + t0, ld,
                                                          pb.sel + (size_t)t0 * QSA_SEL, pb.nsel + t0);
                    }
                }
                mark("p_qsa_select");
                l_attn_prefill(T, getenv("WHIZZFER_ATTN2") != nullptr, pb.qatt, kvl, pb.qkv, pos0, pb.sel,
                               any_sel ? pb.nsel : nullptr, pb.att);
                mark("p_attn_kernel");
            }
            k_quant_rows<<<dim3(4096 / 32 / 8, T), 256, 0, s0>>>(pb.att, 4096, pb.aq);
            mark("p_attn_core");
            if (use_mmq) mmq<4096, 64, T_Q8R_ID>(s0, seg1(y.wo), T, pb.aq, OutCombineB{pb.res, pb.lo});
            else gemmq<4096, 8, T_Q8R_ID>(s0, seg1(y.wo), T, pb.aq, OutCombineB{pb.res, pb.lo});
            mark("p_attn_out");
        }
        // ---- MoE
        hc_mix_b<T_Q8R_ID, T_Q6_K>(s0, y.hc_fn, y.hc_fdi, y.hc_fup, pb.res, eps, T, pb);
        mark("p_hcmix");
        router_pre(dim3((T + 3) / 4, (NEXP + 1 + 3) / 4), s0, y.router, y.sg, pb.mixed, T, pb.rlog);
        const bool local = y.moe_dev == 0;
        if (local) CK(cudaMemsetAsync(pb.counts, 0, 256 * 4, s0));
        k_topk_b<<<(T + 7) / 8, 256, 0, s0>>>(pb.rlog, T, pb.ids, pb.wts, pb.sg, local ? pb.counts : nullptr);
        if (rdump_on) {
            if ((int)rdump.size() < n_layer) rdump.resize(n_layer);
            auto& rd = rdump[il];
            const size_t at = rd.size();
            rd.resize(at + (size_t)T * 8);
            CK(cudaMemcpyAsync(rd.data() + at, pb.ids, (size_t)T * 8 * 4, cudaMemcpyDeviceToHost, s0));
            CK(cudaStreamSynchronize(s0));
        }
        mark("p_router");
        if (!local) {
            // ship x and the routes to dev1
            const size_t xb = (size_t)T * NE, sb = (size_t)T * 64 * 4;
            CK(cudaMemcpyAsync(pb.xh, pb.mq.q, xb, cudaMemcpyDeviceToHost, s0));
            CK(cudaMemcpyAsync(pb.xh + xb, pb.mq.d, sb, cudaMemcpyDeviceToHost, s0));
            CK(cudaMemcpyAsync(pb.xh + xb + sb, pb.mq.s, sb, cudaMemcpyDeviceToHost, s0));
            CK(cudaMemcpyAsync(pb.xh + xb + 2 * sb, pb.ids, T * 8 * 4, cudaMemcpyDeviceToHost, s0));
            CK(cudaMemcpyAsync(pb.xh + xb + 2 * sb + T * 32, pb.wts, T * 8 * 4, cudaMemcpyDeviceToHost, s0));
            CK(cudaEventRecord(ev_to1, s0));
            CK(cudaStreamWaitEvent(s1, ev_to1, 0));
            CK(cudaSetDevice(cfg.dev1));
            CK(cudaMemcpyAsync(pb.x1.q, pb.xh, xb, cudaMemcpyHostToDevice, s1));
            CK(cudaMemcpyAsync(pb.x1.d, pb.xh + xb, sb, cudaMemcpyHostToDevice, s1));
            CK(cudaMemcpyAsync(pb.x1.s, pb.xh + xb + sb, sb, cudaMemcpyHostToDevice, s1));
            CK(cudaMemcpyAsync(pb.ids1, pb.xh + xb + 2 * sb, T * 8 * 4, cudaMemcpyHostToDevice, s1));
            CK(cudaMemcpyAsync(pb.wts1, pb.xh + xb + 2 * sb + T * 32, T * 8 * 4, cudaMemcpyHostToDevice, s1));
            CK(cudaMemsetAsync(pb.counts1, 0, 256 * 4, s1));
            k_count_b<<<(T * 8 + 255) / 256, 256, 0, s1>>>(pb.ids1, T * 8, pb.counts1);
            k_scan_work<<<1, 256, 0, s1>>>(pb.counts1, pb.offs1, pb.fill1, pb.work1, pb.nwork1, 32);
            k_scatter_b<<<(T * 8 + 255) / 256, 256, 0, s1>>>(pb.ids1, T, pb.offs1, pb.fill1, pb.list1);
            if (use_mmq) {
                const int mi = T * 8 / 32 + NEXP;
                mmq_g<NE, 32, T_IQ4_XS>(s1, seg2(y.gate_e, y.up_e), T, NEXP, pb.x1, pb.counts1, pb.offs1, pb.list1, 3, y.gate_e.estride, pb.gu1, 1024, pb.work1, pb.nwork1, mi);
                k_moe_act<<<dim3(2, T * 8), 256, 0, s1>>>(pb.gu1, pb.hq1);
                mmq_g<FFE, 32, T_Q4_K>(s1, seg1(y.down_e), T, NEXP, pb.hq1, pb.counts1, pb.offs1, pb.list1, 0, y.down_e.estride, pb.yp1, NE, pb.work1, pb.nwork1, mi);
            } else {
            k_moe_gateup_b<T_IQ4_XS><<<dim3((T + 15) / 16, FFE / 8, NEXP), 256, 0, s1>>>(y.gate_e.d, y.up_e.d, y.gate_e.row_bytes,
                y.gate_e.estride, pb.counts1, pb.offs1, pb.list1, pb.x1, pb.hp1, 3);
            k_quant_rows<<<dim3(FFE / 32 / 8, T * 8), 256, 0, s1>>>(pb.hp1, FFE, pb.hq1);
            k_moe_down_b<T_Q4_K><<<dim3((T + 15) / 16, NE / 16, NEXP), 256, 0, s1>>>(y.down_e.d, y.down_e.row_bytes, y.down_e.estride,
                pb.counts1, pb.offs1, pb.list1, pb.hq1, pb.yp1);
            }
            k_moe_combine_b<<<dim3(T, NE / 256), 256, 0, s1>>>(pb.yp1, pb.wts1, nullptr, nullptr, nullptr, nullptr, nullptr, pb.part1);
            CK(cudaMemcpyAsync(pb.parth, pb.part1, (size_t)T * NE * 4, cudaMemcpyDeviceToHost, s1));
            CK(cudaEventRecord(ev_to0, s1));
            CK(cudaSetDevice(cfg.dev0));
        } else {
            k_scan_work<<<1, 256, 0, s0>>>(pb.counts, pb.offs, pb.fill, pb.work, pb.nwork, 32);
            k_scatter_b<<<(T * 8 + 255) / 256, 256, 0, s0>>>(pb.ids, T, pb.offs, pb.fill, pb.list);
            mark("p_moe_group");
            if (use_mmq) {
                const int mi = T * 8 / 32 + NEXP;
                mmq_g<NE, 32, T_IQ4_XS>(s0, seg2(y.gate_e, y.up_e), T, NEXP, pb.mq, pb.counts, pb.offs, pb.list, 3, y.gate_e.estride, pb.gu, 1024, pb.work, pb.nwork, mi);
                k_moe_act<<<dim3(2, T * 8), 256, 0, s0>>>(pb.gu, pb.hq);
                mark("p_moe_gateup");
                mmq_g<FFE, 32, T_Q4_K>(s0, seg1(y.down_e), T, NEXP, pb.hq, pb.counts, pb.offs, pb.list, 0, y.down_e.estride, pb.yp, NE, pb.work, pb.nwork, mi);
            } else {
            k_moe_gateup_b<T_IQ4_XS><<<dim3((T + 15) / 16, FFE / 8, NEXP), 256, 0, s0>>>(y.gate_e.d, y.up_e.d, y.gate_e.row_bytes,
                y.gate_e.estride, pb.counts, pb.offs, pb.list, pb.mq, pb.hp, 3);
            mark("p_moe_gateup");
            k_quant_rows<<<dim3(FFE / 32 / 8, T * 8), 256, 0, s0>>>(pb.hp, FFE, pb.hq);
            k_moe_down_b<T_Q4_K><<<dim3((T + 15) / 16, NE / 16, NEXP), 256, 0, s0>>>(y.down_e.d, y.down_e.row_bytes, y.down_e.estride,
                pb.counts, pb.offs, pb.list, pb.hq, pb.yp);
            }
            mark("p_moe_down");
        }
        // shared expert (dev0) as a one-expert group over all tokens
        if (use_mmq) {
            mmq_g<NE, 64, T_Q8R_ID>(s0, seg2(y.gate_s, y.up_s), T, 1, pb.mq, pb.icount, pb.ioffs, pb.ilist, 0, 0, pb.gush, 1024);
            k_moe_act<<<dim3(2, T), 256, 0, s0>>>(pb.gush, pb.hshq);
            mmq_g<FFE, 64, T_Q8R_ID>(s0, seg1(y.down_s), T, 1, pb.hshq, pb.icount, pb.ioffs, pb.ilist, 0, 0, pb.ysh, NE);
        } else {
        k_moe_gateup_b<T_Q8R_ID><<<dim3((T + 15) / 16, FFE / 8, 1), 256, 0, s0>>>(y.gate_s.d, y.up_s.d, y.gate_s.row_bytes, 0,
            pb.icount, pb.ioffs, pb.ilist, pb.mq, pb.hsh, 0);
        k_quant_rows<<<dim3(FFE / 32 / 8, T), 256, 0, s0>>>(pb.hsh, FFE, pb.hshq);
        k_moe_down_b<T_Q8R_ID><<<dim3((T + 15) / 16, NE / 16, 1), 256, 0, s0>>>(y.down_s.d, y.down_s.row_bytes, 0,
            pb.icount, pb.ioffs, pb.ilist, pb.hshq, pb.ysh);
        }
        mark("p_shared");
        if (local) {
            k_moe_combine_b<<<dim3(T, NE / 256), 256, 0, s0>>>(pb.yp, pb.wts, pb.sg, pb.ysh, nullptr, pb.lo, pb.res, nullptr);
        } else {
            CK(cudaStreamWaitEvent(s0, ev_to0, 0));
            CK(cudaMemcpyAsync(pb.ext, pb.parth, (size_t)T * NE * 4, cudaMemcpyHostToDevice, s0));
            k_moe_combine_b<<<dim3(T, NE / 256), 256, 0, s0>>>(nullptr, nullptr, pb.sg, pb.ysh, pb.ext, pb.lo, pb.res, nullptr);
            mark("p_moe_remote_wait");
        }
        mark("p_combine");
        if (dump) {
            CK(cudaStreamSynchronize(s0));
            size_t off = dumpbuf.size();
            dumpbuf.resize(off + HCD);
            CK(cudaMemcpy(dumpbuf.data() + off, pb.res + (size_t)(T - 1) * HCD, HCD * 4, cudaMemcpyDeviceToHost));
        }
    }
    if (mtp_on && slot == 0 && claim_mtp && (pos0 == 0 || (mtp_slot0_synced && mtp_slot0_pos == pos0))) {
        // MTP cache entries of the chunk's positions on slot 0: (final residual of the previous position, token).
        Layer& y = M;
        Q8B mx;
        mx.q = (int8_t*)pb.yp;
        mx.d = (float*)((int8_t*)pb.yp + (size_t)T * 16384);
        mx.s = mx.d + (size_t)T * 512;
        k_mtp_prep_b<<<dim3(4, T), 256, 0, s0>>>(pb.emb, pb.res, mtp_hprev, m_enorm.f(), m_hnorm.f(), eps, mx);
        mmq<4096, 64, T_Q5_K>(s0, seg1(m_eh), 4 * T, mx, OutStoreB{pb.pkey, NE});
        hc_mix_b<T_Q5_K, T_Q5_K>(s0, y.hc_an, y.hc_adi, y.hc_aup, pb.pkey, eps, T, pb);
        Segs sg; sg.n = 3;
        sg.s[0] = {y.wq.d, (int)y.wq.ne[1], y.wq.row_bytes, 0};
        sg.s[1] = {y.wk.d, (int)y.wk.ne[1], y.wk.row_bytes, 8192};
        sg.s[2] = {y.wv.d, (int)y.wv.ne[1], y.wv.row_bytes, 8704};
        mmq<NE, 64, T_Q5_K>(s0, sg, T, pb.mq, OutStoreB{pb.qkv, 9216});
        l_qk_prep_b(T, pb.qkv, y, pb.qatt, kv_mtp(), pos0);
        k_gemm_bf16_b<<<dim3((T + 3) / 4, 128 / 8), 256, 0, s0>>>((const __nv_bfloat16*)y.ik.d, 128, pb.mixed, T, pb.kib_raw);
        k_idx_prep_b<<<dim3(T, 5), 128, 0, s0>>>(pb.qib_raw, pb.kib_raw, y.iqn.f(), pos0, rope_base, n_rot, raw_m, pb.qib);
        const int b_first = pos0 / 4, b_end = (pos0 + T) / 4;
        if (b_end > b_first) l_idx_pool_b(b_end - b_first, raw_m, y, b_first, pool_m);
        CK(cudaMemcpyAsync(mtp_hprev, pb.res + (size_t)(T - 1) * HCD, HCD * 4, cudaMemcpyDeviceToDevice, s0));
        mark("p_mtp");
        spec_need0 = true;
        mtp_slot0_synced = true;
        mtp_slot0_pos = pos0 + T;
    } else if (slot == 0) {
        mtp_slot0_synced = false;
    }
    if (all_logits && slot == 0) {  // debug: logits for every position of the chunk
        hc_mix_b<T_Q8R_ID, T_Q8R_ID>(s0, out_hc_norm, out_hc_down, out_hc_up, pb.res, eps, T, pb);
        float* lg_all = (float*)dmalloc((size_t)T * n_vocab * 4);
        CK(cudaDeviceSynchronize());  // dmalloc's memset runs on the legacy stream
        gemmq<NE, 16, T_Q6_K>(s0, seg1(output), T, pb.mq, OutStoreB{lg_all, n_vocab});
        const size_t off = all_logits_buf.size();
        all_logits_buf.resize(off + (size_t)T * n_vocab);
        CK(cudaMemcpy(all_logits_buf.data() + off, lg_all, (size_t)T * n_vocab * 4, cudaMemcpyDeviceToHost));
        CK(cudaFree(lg_all));
    }
    st.pos = pos0 + T;
    if (slot == 0) { pos = st.pos; hist = st.hist; }
    if (!compute_logits) {
        CK(cudaStreamSynchronize(s0));
        if (prof) prof_collect();
        return 0;
    }
    // head on the last token, through the decode kernels
    CK(cudaMemcpyAsync(res, pb.res + (size_t)(T - 1) * HCD, HCD * 4, cudaMemcpyDeviceToDevice, s0));
    hc_mix<T_Q8R_ID, T_Q8R_ID>(s0, out_hc_norm, out_hc_down, out_hc_up, res, eps, part, rstd, lo_f, mixed, mixed_q);
    gemvq<NE, T_Q6_K>(s0, seg1(output), mixed_q, OutStore{logits, 1.f});
    CK(cudaMemsetAsync(best, 0, 8, s0));
    k_argmax<<<128, 256, 0, s0>>>(logits, n_vocab, best);
    const bool do_samp = (slot == 0) ? samp_on : (st.temp > 0.f);
    if (do_samp) {
        if (!samp_dev) alloc_samp();
        const int pl = pos0 + T - 1;  // the sampled token goes to pos0 + T
        if (slot == 0) {
            CK(cudaMemcpyAsync(samp_pos, &pl, 4, cudaMemcpyHostToDevice, s0));
            sample_rows(logits, n_vocab, best, 1, samp_pos, 1, 0, nullptr);
        } else {
            if (!batch_samp_dev) { batch_samp_dev = (SampPar*)dmalloc(sizeof(SampPar)); batch_samp_pos = (int*)dmalloc(16); }
            SampPar sp{1.f / st.temp, st.top_p, st.top_k, 0, st.seed};
            CK(cudaMemcpyAsync(batch_samp_dev, &sp, sizeof(SampPar), cudaMemcpyHostToDevice, s0));
            CK(cudaMemcpyAsync(batch_samp_pos, &pl, 4, cudaMemcpyHostToDevice, s0));
            k_samp_scan<<<dim3(96, 1), 256, 0, s0>>>(logits, n_vocab, best, batch_samp_dev, samp_cand, n_vocab, samp_cnt, samp_z);
            k_samp_pick<<<1, 1024, 0, s0>>>(logits, n_vocab, best, batch_samp_dev, batch_samp_pos, 0, 1, 0, samp_cand,
                                            n_vocab, samp_cnt, samp_z, nullptr, nullptr);
        }
    }
    CK(cudaMemcpyAsync(best_host, best, 8, cudaMemcpyDeviceToHost, s0));
    CK(cudaStreamSynchronize(s0));
    if (prof) prof_collect();
    unsigned long long k = *best_host;
    const int nxt = (int)(0xFFFFFFFFu - (unsigned)(k & 0xFFFFFFFFu));
    st.cur_tok = nxt;
    return nxt;
}

int Engine::Impl::decode_batch_slots(const int* slot_ids, int B, int* out_toks) {
    if (!slot_ids || B <= 0 || !out_toks) return 0;
    if (!pb_ready) alloc_prefill();
    CK(cudaSetDevice(cfg.dev0));
    if (!d_bp) {
        d_bp = (Q4BatchParams*)dmalloc(sizeof(Q4BatchParams));
        CK(cudaHostAlloc(&h_bp, sizeof(Q4BatchParams), cudaHostAllocPortable));
        batch_best = (unsigned long long*)dmalloc(NTV * 8);
        CK(cudaHostAlloc(&batch_best_host, NTV * 8, cudaHostAllocPortable));
        batch_samp_dev = (SampPar*)dmalloc(sizeof(SampPar));
        batch_samp_pos = (int*)dmalloc(16);
        if (!mtp_on) batch_logits = (float*)dmalloc((size_t)NTV * n_vocab * 4);
    }

    int act_slots[Q4_MAX_BATCH], act_toks[Q4_MAX_BATCH], act_pos[Q4_MAX_BATCH], act_idx[Q4_MAX_BATCH];
    int n_act = 0;
    const int nB = std::min(B, Q4_MAX_BATCH);
    bool touches_slot0 = false;
    for (int i = 0; i < nB; ++i) {
        out_toks[i] = -1;
        const int s = slot_ids[i];
        if (s < 0 || s >= max_slots) continue;
        SlotState& st = slot_st[s];
        if (s == 0 && pos != st.pos) { st.pos = pos; st.hist = hist; }
        if (st.cur_tok < 0 || st.pos >= cfg.max_ctx) continue;
        act_slots[n_act] = s;
        act_toks[n_act]  = st.cur_tok;
        act_pos[n_act]   = st.pos;
        act_idx[n_act]   = i;
        if (s == 0) touches_slot0 = true;
        n_act++;
    }
    if (n_act == 0) return 0;

    if (touches_slot0) {
        gdn_flush();
        mtp_slot0_synced = false;
    }

    h_bp->B = n_act;
    int max_pos = 0;
    for (int b = 0; b < n_act; ++b) {
        const int s = act_slots[b];
        const SlotState& st = slot_st[s];
        h_bp->slots[b] = s;
        h_bp->positions[b] = act_pos[b];
        max_pos = std::max(max_pos, act_pos[b]);
        const size_t hn = st.hist.size();
        prepare_row(act_toks[b], hn >= 1 ? st.hist[hn - 1] : -1, hn >= 2 ? st.hist[hn - 2] : -1,
                    pb.in_host + (size_t)b * 2 * NE);
    }
    CK(cudaMemcpyAsync(d_bp, h_bp, sizeof(Q4BatchParams), cudaMemcpyHostToDevice, s0));
    CK(cudaMemcpy2DAsync(pb.emb, NE * 4, pb.in_host, 2 * NE * 4, NE * 4, n_act, cudaMemcpyHostToDevice, s0));
    CK(cudaMemcpy2DAsync(pb.ple, NE * 4, pb.in_host + NE, 2 * NE * 4, NE * 4, n_act, cudaMemcpyHostToDevice, s0));

    k_embed_b<<<dim3(NE / 256, n_act), 256, 0, s0>>>(pb.emb, n_act, pb.res);
    k_iota<<<(n_act + 255) / 256, 256, 0, s0>>>(pb.ilist, pb.icount, pb.ioffs, n_act);

    const int pool_stride = cfg.max_ctx / 4 + 1;
    const bool any_sel = qsa_on && (max_pos + 1) / 4 > QSA_TOPB;

    for (int il = 0; il < n_layer; ++il) {
        Layer& y = L[il];
        if (il == ple_layer) {
            k_gemm_bf16_b<<<dim3((n_act + 3) / 4, HCD / 8), 256, 0, s0>>>((const __nv_bfloat16*)y.ple_key.d, HCD, pb.ple, n_act, pb.pkey);
            k_gemm_bf16_b<<<dim3((n_act + 3) / 4, NE / 8), 256, 0, s0>>>((const __nv_bfloat16*)y.ple_val.d, NE, pb.ple, n_act, pb.pval);
            k_ple_stats_b<<<n_act, 256, 0, s0>>>(pb.pkey, pb.pval, pb.res, y.ple_nk.f(), y.ple_nq.f(), eps, pb.pst);
            k_ple_apply_batch<<<dim3(HCD / 256, n_act), 256, 0, s0>>>(pb.pval, pb.pst, y.ple_nc.f(), y.ple_conv.f(),
                                                                      ple_ring, pb.res, eps, d_bp);
        }
        hc_mix_b<T_Q8R_ID, T_Q6_K>(s0, y.hc_an, y.hc_adi, y.hc_aup, pb.res, eps, n_act, pb);
        if (y.recur) {
            Segs sg; sg.n = 2;
            sg.s[0] = {y.qkvz.d, (int)y.qkvz.ne[1], y.qkvz.row_bytes, 0};
            sg.s[1] = {y.ba.d, (int)y.ba.ne[1], y.ba.row_bytes, 12288};
            if (use_mmq) mmq<NE, 64, T_Q5_K, T_Q8R_ID>(s0, sg, n_act, pb.mq, OutStoreB{pb.qkvz, 12352});
            else gemmq<NE, 16, T_Q5_K, T_Q8R_ID>(s0, sg, n_act, pb.mq, OutStoreB{pb.qkvz, 12352});
            k_gdn_conv_batch<<<dim3(8192 / 256, n_act), 256, 0, s0>>>(pb.qkvz, y.conv.f(), gdn_ring, n_gdn, y.gdn_idx, pb.conv, d_bp);
            k_gdn_prep_b<<<n_act, 256, 0, s0>>>(pb.conv, pb.qkvz, y.dt.f(), y.a.f(), eps, pb.qn, pb.kn, pb.gb);
            k_gdn_step_batch<<<dim3(32, 4, n_act), 128, 0, s0>>>(pb.qn, pb.kn, pb.conv, pb.gb, gdn_S, n_gdn, y.gdn_idx, pb.o, d_bp);
            k_gdn_post_b<<<dim3(n_act, 32), 128, 0, s0>>>(pb.o, pb.qkvz, y.ssm_norm.f(), eps, pb.oq);
            if (use_mmq) mmq<4096, 64, T_Q8R_ID>(s0, seg1(y.ssm_out), n_act, pb.oq, OutCombineB{pb.res, pb.lo});
            else gemmq<4096, 8, T_Q8R_ID>(s0, seg1(y.ssm_out), n_act, pb.oq, OutCombineB{pb.res, pb.lo});
        } else {
            Segs sg; sg.n = 3;
            sg.s[0] = {y.wq.d, (int)y.wq.ne[1], y.wq.row_bytes, 0};
            sg.s[1] = {y.wk.d, (int)y.wk.ne[1], y.wk.row_bytes, 8192};
            sg.s[2] = {y.wv.d, (int)y.wv.ne[1], y.wv.row_bytes, 8704};
            if (use_mmq) mmq<NE, 64, T_Q8R_ID>(s0, sg, n_act, pb.mq, OutStoreB{pb.qkv, 9216});
            else gemmq<NE, 16, T_Q8R_ID>(s0, sg, n_act, pb.mq, OutStoreB{pb.qkv, 9216});
            if (cfg.kv8)
                k_qk_prep_batch<int8_t><<<dim3(n_act, 18), 256, 0, s0>>>(pb.qkv, y.qn.f(), y.kn.f(), pb.qatt,
                    (int8_t*)kc, (int8_t*)vc, kcs, vcs, n_attn, y.attn_idx, cfg.max_ctx, eps, rope_base, n_rot, d_bp);
            else
                k_qk_prep_batch<__half><<<dim3(n_act, 18), 256, 0, s0>>>(pb.qkv, y.qn.f(), y.kn.f(), pb.qatt,
                    (__half*)kc, (__half*)vc, nullptr, nullptr, n_attn, y.attn_idx, cfg.max_ctx, eps, rope_base, n_rot, d_bp);

            k_gemm_bf16_b<<<dim3((n_act + 3) / 4, 128 / 8), 256, 0, s0>>>((const __nv_bfloat16*)y.ik.d, 128, pb.mixed, n_act, pb.kib_raw);
            if (any_sel) k_gemm_bf16_b<<<dim3((n_act + 3) / 4, 512 / 8), 256, 0, s0>>>((const __nv_bfloat16*)y.iq.d, 512, pb.mixed, n_act, pb.qib_raw);

            if (cfg.pool16)
                k_idx_prep_batch<__half><<<dim3(n_act, 5), 128, 0, s0>>>(pb.qib_raw, pb.kib_raw, y.iqn.f(), y.ikn.f(),
                    rope_base, n_rot, idx_raw, (__half*)idx_pool, n_attn, y.attn_idx, pool_stride, pb.qib, d_bp);
            else
                k_idx_prep_batch<float><<<dim3(n_act, 5), 128, 0, s0>>>(pb.qib_raw, pb.kib_raw, y.iqn.f(), y.ikn.f(),
                    rope_base, n_rot, idx_raw, (float*)idx_pool, n_attn, y.attn_idx, pool_stride, pb.qib, d_bp);

            if (any_sel) {
                const int max_nv = (max_pos + 1) / 4;
                if (cfg.pool16)
                    k_qsa_score_batch<__half><<<dim3((max_nv + 127) / 128, n_act), 128, 0, s0>>>(
                        pb.qib, (const __half*)idx_pool, n_attn, y.attn_idx, pool_stride, pool_stride, pb.scores, d_bp);
                else
                    k_qsa_score_batch<float><<<dim3((max_nv + 127) / 128, n_act), 128, 0, s0>>>(
                        pb.qib, (const float*)idx_pool, n_attn, y.attn_idx, pool_stride, pool_stride, pb.scores, d_bp);
                k_qsa_topk_batch<<<n_act, 1024, 0, s0>>>(pb.scores, pool_stride, pb.sel, pb.nsel, d_bp);
            }

            if (cfg.kv8)
                k_attn_batch<int8_t><<<dim3(n_act, 2), 256, 0, s0>>>(pb.qatt, (const int8_t*)kc, (const int8_t*)vc,
                    kcs, vcs, n_attn, y.attn_idx, cfg.max_ctx, pb.qkv, 1.f / 16.f, pb.sel, any_sel ? pb.nsel : nullptr, pb.att, d_bp);
            else
                k_attn_batch<__half><<<dim3(n_act, 2), 256, 0, s0>>>(pb.qatt, (const __half*)kc, (const __half*)vc,
                    nullptr, nullptr, n_attn, y.attn_idx, cfg.max_ctx, pb.qkv, 1.f / 16.f, pb.sel, any_sel ? pb.nsel : nullptr, pb.att, d_bp);

            k_quant_rows<<<dim3(4096 / 32 / 8, n_act), 256, 0, s0>>>(pb.att, 4096, pb.aq);
            if (use_mmq) mmq<4096, 64, T_Q8R_ID>(s0, seg1(y.wo), n_act, pb.aq, OutCombineB{pb.res, pb.lo});
            else gemmq<4096, 8, T_Q8R_ID>(s0, seg1(y.wo), n_act, pb.aq, OutCombineB{pb.res, pb.lo});
        }
        // ---- MoE (reuses exact batched MoE path across dev0 + optional dev1!)
        hc_mix_b<T_Q8R_ID, T_Q6_K>(s0, y.hc_fn, y.hc_fdi, y.hc_fup, pb.res, eps, n_act, pb);
        router_pre(dim3((n_act + 3) / 4, (NEXP + 1 + 3) / 4), s0, y.router, y.sg, pb.mixed, n_act, pb.rlog);
        const bool local = y.moe_dev == 0;
        if (local) CK(cudaMemsetAsync(pb.counts, 0, 256 * 4, s0));
        k_topk_b<<<(n_act + 7) / 8, 256, 0, s0>>>(pb.rlog, n_act, pb.ids, pb.wts, pb.sg, local ? pb.counts : nullptr);
        if (!local) {
            const size_t xb = (size_t)n_act * NE, sb = (size_t)n_act * 64 * 4;
            CK(cudaMemcpyAsync(pb.xh, pb.mq.q, xb, cudaMemcpyDeviceToHost, s0));
            CK(cudaMemcpyAsync(pb.xh + xb, pb.mq.d, sb, cudaMemcpyDeviceToHost, s0));
            CK(cudaMemcpyAsync(pb.xh + xb + sb, pb.mq.s, sb, cudaMemcpyDeviceToHost, s0));
            CK(cudaMemcpyAsync(pb.xh + xb + 2 * sb, pb.ids, n_act * 8 * 4, cudaMemcpyDeviceToHost, s0));
            CK(cudaMemcpyAsync(pb.xh + xb + 2 * sb + n_act * 32, pb.wts, n_act * 8 * 4, cudaMemcpyDeviceToHost, s0));
            CK(cudaEventRecord(ev_to1, s0));
            CK(cudaStreamWaitEvent(s1, ev_to1, 0));
            CK(cudaSetDevice(cfg.dev1));
            CK(cudaMemcpyAsync(pb.x1.q, pb.xh, xb, cudaMemcpyHostToDevice, s1));
            CK(cudaMemcpyAsync(pb.x1.d, pb.xh + xb, sb, cudaMemcpyHostToDevice, s1));
            CK(cudaMemcpyAsync(pb.x1.s, pb.xh + xb + sb, sb, cudaMemcpyHostToDevice, s1));
            CK(cudaMemcpyAsync(pb.ids1, pb.xh + xb + 2 * sb, n_act * 8 * 4, cudaMemcpyHostToDevice, s1));
            CK(cudaMemcpyAsync(pb.wts1, pb.xh + xb + 2 * sb + n_act * 32, n_act * 8 * 4, cudaMemcpyHostToDevice, s1));
            CK(cudaMemsetAsync(pb.counts1, 0, 256 * 4, s1));
            k_count_b<<<(n_act * 8 + 255) / 256, 256, 0, s1>>>(pb.ids1, n_act * 8, pb.counts1);
            k_scan_work<<<1, 256, 0, s1>>>(pb.counts1, pb.offs1, pb.fill1, pb.work1, pb.nwork1, 32);
            k_scatter_b<<<(n_act * 8 + 255) / 256, 256, 0, s1>>>(pb.ids1, n_act, pb.offs1, pb.fill1, pb.list1);
            const int mi = n_act * 8 / 32 + NEXP;
            mmq_g<NE, 32, T_IQ4_XS>(s1, seg2(y.gate_e, y.up_e), n_act, NEXP, pb.x1, pb.counts1, pb.offs1, pb.list1, 3, y.gate_e.estride, pb.gu1, 1024, pb.work1, pb.nwork1, mi);
            k_moe_act<<<dim3(2, n_act * 8), 256, 0, s1>>>(pb.gu1, pb.hq1);
            mmq_g<FFE, 32, T_Q4_K>(s1, seg1(y.down_e), n_act, NEXP, pb.hq1, pb.counts1, pb.offs1, pb.list1, 0, y.down_e.estride, pb.yp1, NE, pb.work1, pb.nwork1, mi);
            k_moe_combine_b<<<dim3(n_act, NE / 256), 256, 0, s1>>>(pb.yp1, pb.wts1, nullptr, nullptr, nullptr, nullptr, nullptr, pb.part1);
            CK(cudaMemcpyAsync(pb.parth, pb.part1, (size_t)n_act * NE * 4, cudaMemcpyDeviceToHost, s1));
            CK(cudaEventRecord(ev_to0, s1));
            CK(cudaSetDevice(cfg.dev0));
        } else {
            k_scan_work<<<1, 256, 0, s0>>>(pb.counts, pb.offs, pb.fill, pb.work, pb.nwork, 32);
            k_scatter_b<<<(n_act * 8 + 255) / 256, 256, 0, s0>>>(pb.ids, n_act, pb.offs, pb.fill, pb.list);
            const int mi = n_act * 8 / 32 + NEXP;
            mmq_g<NE, 32, T_IQ4_XS>(s0, seg2(y.gate_e, y.up_e), n_act, NEXP, pb.mq, pb.counts, pb.offs, pb.list, 3, y.gate_e.estride, pb.gu, 1024, pb.work, pb.nwork, mi);
            k_moe_act<<<dim3(2, n_act * 8), 256, 0, s0>>>(pb.gu, pb.hq);
            mmq_g<FFE, 32, T_Q4_K>(s0, seg1(y.down_e), n_act, NEXP, pb.hq, pb.counts, pb.offs, pb.list, 0, y.down_e.estride, pb.yp, NE, pb.work, pb.nwork, mi);
        }
        mmq_g<NE, 64, T_Q8R_ID>(s0, seg2(y.gate_s, y.up_s), n_act, 1, pb.mq, pb.icount, pb.ioffs, pb.ilist, 0, 0, pb.gush, 1024);
        k_moe_act<<<dim3(2, n_act), 256, 0, s0>>>(pb.gush, pb.hshq);
        mmq_g<FFE, 64, T_Q8R_ID>(s0, seg1(y.down_s), n_act, 1, pb.hshq, pb.icount, pb.ioffs, pb.ilist, 0, 0, pb.ysh, NE);
        if (local) {
            k_moe_combine_b<<<dim3(n_act, NE / 256), 256, 0, s0>>>(pb.yp, pb.wts, pb.sg, pb.ysh, nullptr, pb.lo, pb.res, nullptr);
        } else {
            CK(cudaStreamWaitEvent(s0, ev_to0, 0));
            CK(cudaMemcpyAsync(pb.ext, pb.parth, (size_t)n_act * NE * 4, cudaMemcpyHostToDevice, s0));
            k_moe_combine_b<<<dim3(n_act, NE / 256), 256, 0, s0>>>(nullptr, nullptr, pb.sg, pb.ysh, pb.ext, pb.lo, pb.res, nullptr);
        }
    }

    // Final HC mix + chunked LM head + per-slot argmax/sampling
    hc_mix_b<T_Q8R_ID, T_Q8R_ID>(s0, out_hc_norm, out_hc_down, out_hc_up, pb.res, eps, n_act, pb);
    float* blg = mtp_on ? logits_v : batch_logits;
    for (int off = 0; off < n_act; off += NTV) {
        const int cn = std::min(NTV, n_act - off);
        Q8B sub_mq;
        sub_mq.q = pb.mq.q + (size_t)off * NE;
        sub_mq.d = pb.mq.d + (size_t)off * 64;
        sub_mq.s = pb.mq.s + (size_t)off * 64;
        mmq<NE, 64, T_Q6_K>(s0, seg1(output), cn, sub_mq, OutStoreB{blg, n_vocab});
        CK(cudaMemsetAsync(batch_best, 0, (size_t)cn * 8, s0));
        for (int r = 0; r < cn; ++r) {
            k_argmax<<<128, 256, 0, s0>>>(blg + (size_t)r * n_vocab, n_vocab, batch_best + r);
        }
        for (int r = 0; r < cn; ++r) {
            const SlotState& st = slot_st[act_slots[off + r]];
            if (st.temp > 0.f) {
                if (!samp_dev) alloc_samp();
                SampPar sp{1.f / st.temp, st.top_p, st.top_k, 0, st.seed};
                const int pp = act_pos[off + r];
                CK(cudaMemcpyAsync(batch_samp_dev, &sp, sizeof(SampPar), cudaMemcpyHostToDevice, s0));
                CK(cudaMemcpyAsync(batch_samp_pos, &pp, 4, cudaMemcpyHostToDevice, s0));
                k_samp_scan<<<dim3(96, 1), 256, 0, s0>>>(blg + (size_t)r * n_vocab, n_vocab, batch_best + r,
                                                         batch_samp_dev, samp_cand, n_vocab, samp_cnt, samp_z);
                k_samp_pick<<<1, 1024, 0, s0>>>(blg + (size_t)r * n_vocab, n_vocab, batch_best + r, batch_samp_dev,
                                                batch_samp_pos, 0, 1, 0, samp_cand, n_vocab, samp_cnt, samp_z,
                                                nullptr, nullptr);
            }
        }
        CK(cudaMemcpyAsync(batch_best_host, batch_best, (size_t)cn * 8, cudaMemcpyDeviceToHost, s0));
        CK(cudaStreamSynchronize(s0));
        for (int r = 0; r < cn; ++r) {
            const int nxt = (int)(0xFFFFFFFFu - (unsigned)(batch_best_host[r] & 0xFFFFFFFFu));
            const int s = act_slots[off + r];
            SlotState& st = slot_st[s];
            st.hist.push_back(act_toks[off + r]);
            st.pos = act_pos[off + r] + 1;
            st.cur_tok = nxt;
            if (s == 0) { pos = st.pos; hist = st.hist; }
            out_toks[act_idx[off + r]] = nxt;
        }
    }
    return n_act;
}


// self-test: batched kernels vs decode kernels on the same inputs (after a chunked prefill of T tokens)
void Engine::Impl::selftest(int T) {
    CK(cudaSetDevice(cfg.dev0));
    CK(cudaDeviceSynchronize());
    std::vector<float> mb((size_t)T * NE), md(NE), lb((size_t)T * 260), ld(260), yb((size_t)T * 9216), yd(9216);
    // batched hc mix (head weights) over pb.res
    hc_mix_b<T_Q8R_ID, T_Q8R_ID>(s0, out_hc_norm, out_hc_down, out_hc_up, pb.res, eps, T, pb);
    Segs sa; Layer& ya = L[3]; sa.n = 3;
    sa.s[0] = {ya.wq.d, (int)ya.wq.ne[1], ya.wq.row_bytes, 0};
    sa.s[1] = {ya.wk.d, (int)ya.wk.ne[1], ya.wk.row_bytes, 8192};
    sa.s[2] = {ya.wv.d, (int)ya.wv.ne[1], ya.wv.row_bytes, 8704};
    gemmq<NE, 16, T_Q8R_ID>(s0, sa, T, pb.mq, OutStoreB{pb.qkv, 9216});
    CK(cudaStreamSynchronize(s0));
    CK(cudaMemcpy(mb.data(), pb.mixed, mb.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(lb.data(), pb.lo, lb.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(yb.data(), pb.qkv, yb.size() * 4, cudaMemcpyDeviceToHost));
    double worst_m = 0, worst_l = 0, worst_y = 0;
    for (int t = 0; t < T; ++t) {
        CK(cudaMemcpy(res, pb.res + (size_t)t * HCD, HCD * 4, cudaMemcpyDeviceToDevice));
        hc_mix<T_Q8R_ID, T_Q8R_ID>(s0, out_hc_norm, out_hc_down, out_hc_up, res, eps, part, rstd, lo_f, mixed, mixed_q);
        gemvq<NE, T_Q8R_ID>(s0, sa, mixed_q, OutStore{qkv, 1.f});
        CK(cudaStreamSynchronize(s0));
        CK(cudaMemcpy(md.data(), mixed, NE * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ld.data(), lo_f, 256 * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(yd.data(), qkv, 9216 * 4, cudaMemcpyDeviceToHost));
        double em = 0, nm = 0, el = 0, nl = 0, ey = 0, ny = 0;
        for (int j = 0; j < NE; ++j) { double d = mb[(size_t)t * NE + j] - md[j]; em += d * d; nm += (double)md[j] * md[j]; }
        for (int j = 0; j < 256; ++j) { double d = lb[(size_t)t * 260 + j] - ld[j]; el += d * d; nl += (double)ld[j] * ld[j]; }
        for (int j = 0; j < 9216; ++j) { double d = yb[(size_t)t * 9216 + j] - yd[j]; ey += d * d; ny += (double)yd[j] * yd[j]; }
        const double rm = sqrt(em / nm), rl = sqrt(el / nl), ry = sqrt(ey / ny);
        worst_m = std::max(worst_m, rm); worst_l = std::max(worst_l, rl); worst_y = std::max(worst_y, ry);
        if (t < 10 || rm > 1e-3 || rl > 1e-3 || ry > 1e-2) fprintf(stderr, "  t=%3d  lo %.2e  mixed %.2e  qkv-gemm %.2e\n", t, rl, rm, ry);
    }
    fprintf(stderr, "selftest: worst rel err lo %.2e mixed %.2e qkv-gemm %.2e\n", worst_l, worst_m, worst_y);
    // ---- lm_head (Q6_K) and gdn_in (Q5_K) GEMMs vs GEMV, on the head mixed rows
    {
        const int V = n_vocab;
        float* lg_all = (float*)dmalloc((size_t)T * V * 4);
        CK(cudaDeviceSynchronize());
        gemmq<NE, 16, T_Q6_K>(s0, seg1(output), T, pb.mq, OutStoreB{lg_all, V});
        Segs sg; Layer& y0 = L[0]; sg.n = 2;
        sg.s[0] = {y0.qkvz.d, (int)y0.qkvz.ne[1], y0.qkvz.row_bytes, 0};
        sg.s[1] = {y0.ba.d, (int)y0.ba.ne[1], y0.ba.row_bytes, 12288};
        gemmq<NE, 16, T_Q5_K, T_Q8R_ID>(s0, sg, T, pb.mq, OutStoreB{pb.qkvz, 12352});
        CK(cudaStreamSynchronize(s0));
        std::vector<float> A((size_t)V), B((size_t)V), C(12352), D(12352);
        double wl = 0, wq = 0;
        for (int t = 0; t < T; ++t) {
            CK(cudaMemcpy(mixed_q.q, pb.mq.q + (size_t)t * NE, NE, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(mixed_q.d, pb.mq.d + (size_t)t * 64, 256, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(mixed_q.s, pb.mq.s + (size_t)t * 64, 256, cudaMemcpyDeviceToDevice));
            gemvq<NE, T_Q6_K>(s0, seg1(output), mixed_q, OutStore{logits, 1.f});
            gemvq<NE, T_Q5_K, T_Q8R_ID>(s0, sg, mixed_q, OutStore{qkvz, 1.f});
            CK(cudaStreamSynchronize(s0));
            CK(cudaMemcpy(A.data(), logits, (size_t)V * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(B.data(), lg_all + (size_t)t * V, (size_t)V * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(C.data(), qkvz, 12352 * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(D.data(), pb.qkvz + (size_t)t * 12352, 12352 * 4, cudaMemcpyDeviceToHost));
            double e1 = 0, n1 = 0, e2 = 0, n2 = 0;
            for (int i = 0; i < V; ++i) { double d = A[i] - B[i]; e1 += d * d; n1 += (double)A[i] * A[i]; }
            for (int i = 0; i < 12352; ++i) { double d = C[i] - D[i]; e2 += d * d; n2 += (double)C[i] * C[i]; }
            wl = std::max(wl, sqrt(e1 / n1)); wq = std::max(wq, sqrt(e2 / n2));
        }
        cudaFree(lg_all);
        fprintf(stderr, "selftest: worst rel err lm_head Q6_K gemm %.2e, gdn_in Q5_K gemm %.2e\n", wl, wq);
    }
    // ---- MoE of layer 0 (local experts): batched grouped path vs decode path, compared as res updates
    {
        Layer& y = L[0];
        std::vector<float> r0((size_t)T * HCD), rb((size_t)T * HCD), rd(HCD);
        CK(cudaMemcpy(r0.data(), pb.res, r0.size() * 4, cudaMemcpyDeviceToHost));
        hc_mix_b<T_Q8R_ID, T_Q6_K>(s0, y.hc_fn, y.hc_fdi, y.hc_fup, pb.res, eps, T, pb);
        router_pre(dim3((T + 3) / 4, (NEXP + 1 + 3) / 4), s0, y.router, y.sg, pb.mixed, T, pb.rlog);
        CK(cudaMemsetAsync(pb.counts, 0, 256 * 4, s0));
        k_topk_b<<<(T + 7) / 8, 256, 0, s0>>>(pb.rlog, T, pb.ids, pb.wts, pb.sg, pb.counts);
        k_scan256<<<1, 256, 0, s0>>>(pb.counts, pb.offs, pb.fill);
        k_scatter_b<<<(T * 8 + 255) / 256, 256, 0, s0>>>(pb.ids, T, pb.offs, pb.fill, pb.list);
        k_moe_gateup_b<T_IQ4_XS><<<dim3((T + 15) / 16, FFE / 8, NEXP), 256, 0, s0>>>(y.gate_e.d, y.up_e.d, y.gate_e.row_bytes,
            y.gate_e.estride, pb.counts, pb.offs, pb.list, pb.mq, pb.hp, 3);
        k_quant_rows<<<dim3(FFE / 32 / 8, T * 8), 256, 0, s0>>>(pb.hp, FFE, pb.hq);
        k_moe_down_b<T_Q4_K><<<dim3((T + 15) / 16, NE / 16, NEXP), 256, 0, s0>>>(y.down_e.d, y.down_e.row_bytes, y.down_e.estride,
            pb.counts, pb.offs, pb.list, pb.hq, pb.yp);
        k_iota<<<(T + 255) / 256, 256, 0, s0>>>(pb.ilist, pb.icount, pb.ioffs, T);
        k_moe_gateup_b<T_Q8R_ID><<<dim3((T + 15) / 16, FFE / 8, 1), 256, 0, s0>>>(y.gate_s.d, y.up_s.d, y.gate_s.row_bytes, 0,
            pb.icount, pb.ioffs, pb.ilist, pb.mq, pb.hsh, 0);
        k_quant_rows<<<dim3(FFE / 32 / 8, T), 256, 0, s0>>>(pb.hsh, FFE, pb.hshq);
        k_moe_down_b<T_Q8R_ID><<<dim3((T + 15) / 16, NE / 16, 1), 256, 0, s0>>>(y.down_s.d, y.down_s.row_bytes, 0,
            pb.icount, pb.ioffs, pb.ilist, pb.hshq, pb.ysh);
        k_moe_combine_b<<<dim3(T, NE / 256), 256, 0, s0>>>(pb.yp, pb.wts, pb.sg, pb.ysh, nullptr, pb.lo, pb.res, nullptr);
        CK(cudaStreamSynchronize(s0));
        CK(cudaMemcpy(rb.data(), pb.res, rb.size() * 4, cudaMemcpyDeviceToHost));
        double worst = 0;
        for (int t = 0; t < T; ++t) {
            CK(cudaMemcpy(res, r0.data() + (size_t)t * HCD, HCD * 4, cudaMemcpyHostToDevice));
            hc_mix<T_Q8R_ID, T_Q6_K>(s0, y.hc_fn, y.hc_fdi, y.hc_fup, res, eps, part, rstd, lo_f, mixed, mixed_q);
            router_dec((NEXP + 1 + 3) / 4, s0, y.router, y.sg, mixed, rlog, ticket, route);
            k_moe_gateup2<T_IQ4_XS, T_Q8R_ID><<<dim3(16, NUSED + 1), 256, 0, s0>>>(y.gate_e.d, y.up_e.d, y.gate_e.row_bytes,
                y.gate_e.estride, y.gate_s.d, y.up_s.d, y.gate_s.row_bytes, route, NUSED, mixed_q, h_q);
            k_moe_down2<T_Q4_K, T_Q8R_ID><<<NE / 8, 256, 0, s0>>>(y.down_e.d, y.down_e.row_bytes, y.down_e.estride, y.down_s.d,
                y.down_s.row_bytes, route, NUSED, h_q, 3, nullptr, res, lo_f + 256, nullptr);
            CK(cudaStreamSynchronize(s0));
            CK(cudaMemcpy(rd.data(), res, HCD * 4, cudaMemcpyDeviceToHost));
            double e1 = 0, n1 = 0;
            for (int i = 0; i < HCD; ++i) {
                const double dd = rd[i] - r0[(size_t)t * HCD + i], db = rb[(size_t)t * HCD + i] - r0[(size_t)t * HCD + i];
                e1 += (dd - db) * (dd - db); n1 += dd * dd;
            }
            const double rel = sqrt(e1 / n1);
            worst = std::max(worst, rel);
            if (rel > 1e-3) fprintf(stderr, "  moe t=%d rel err of the update %.3e\n", t, rel);
        }
        fprintf(stderr, "selftest: worst rel err MoE update %.2e\n", worst);
    }
    // ---- tensor-core GEMM vs decode GEMV, per element (gdn_in Q5_K+Q8R, lm_head Q6_K two-scale path)
    {
        const int V = n_vocab;
        float* lg_all = (float*)dmalloc((size_t)T * V * 4);
        CK(cudaDeviceSynchronize());
        mmq<NE, 64, T_Q6_K>(s0, seg1(output), T, pb.mq, OutStoreB{lg_all, V});
        Segs sg; Layer& y0 = L[0]; sg.n = 2;
        sg.s[0] = {y0.qkvz.d, (int)y0.qkvz.ne[1], y0.qkvz.row_bytes, 0};
        sg.s[1] = {y0.ba.d, (int)y0.ba.ne[1], y0.ba.row_bytes, 12288};
        mmq<NE, 64, T_Q5_K, T_Q8R_ID>(s0, sg, T, pb.mq, OutStoreB{pb.qkvz, 12352});
        CK(cudaStreamSynchronize(s0));
        std::vector<float> A((size_t)V), B((size_t)V), C(12352), D(12352);
        double wl = 0, wq = 0;
        for (int t = 0; t < T; ++t) {
            CK(cudaMemcpy(mixed_q.q, pb.mq.q + (size_t)t * NE, NE, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(mixed_q.d, pb.mq.d + (size_t)t * 64, 256, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(mixed_q.s, pb.mq.s + (size_t)t * 64, 256, cudaMemcpyDeviceToDevice));
            gemvq<NE, T_Q6_K>(s0, seg1(output), mixed_q, OutStore{logits, 1.f});
            gemvq<NE, T_Q5_K, T_Q8R_ID>(s0, sg, mixed_q, OutStore{qkvz, 1.f});
            CK(cudaStreamSynchronize(s0));
            CK(cudaMemcpy(A.data(), logits, (size_t)V * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(B.data(), lg_all + (size_t)t * V, (size_t)V * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(C.data(), qkvz, 12352 * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(D.data(), pb.qkvz + (size_t)t * 12352, 12352 * 4, cudaMemcpyDeviceToHost));
            double e1 = 0, n1 = 0, e2 = 0, n2 = 0;
            for (int i = 0; i < V; ++i) { double d = A[i] - B[i]; e1 += d * d; n1 += (double)A[i] * A[i]; }
            for (int i = 0; i < 12352; ++i) { double d = C[i] - D[i]; e2 += d * d; n2 += (double)C[i] * C[i]; }
            wl = std::max(wl, sqrt(e1 / n1)); wq = std::max(wq, sqrt(e2 / n2));
        }
        cudaFree(lg_all);
        fprintf(stderr, "selftest: worst rel err MMQ lm_head Q6_K %.2e, MMQ gdn_in Q5_K %.2e\n", wl, wq);
    }
    // ---- grouped MMQ MoE (layer 0) vs the decode path, as res updates
    {
        Layer& y = L[0];
        std::vector<float> r0((size_t)T * HCD), rb((size_t)T * HCD), rd(HCD);
        CK(cudaMemcpy(r0.data(), pb.res, r0.size() * 4, cudaMemcpyDeviceToHost));
        hc_mix_b<T_Q8R_ID, T_Q6_K>(s0, y.hc_fn, y.hc_fdi, y.hc_fup, pb.res, eps, T, pb);
        router_pre(dim3((T + 3) / 4, (NEXP + 1 + 3) / 4), s0, y.router, y.sg, pb.mixed, T, pb.rlog);
        CK(cudaMemsetAsync(pb.counts, 0, 256 * 4, s0));
        k_topk_b<<<(T + 7) / 8, 256, 0, s0>>>(pb.rlog, T, pb.ids, pb.wts, pb.sg, pb.counts);
        k_scan256<<<1, 256, 0, s0>>>(pb.counts, pb.offs, pb.fill);
        k_scatter_b<<<(T * 8 + 255) / 256, 256, 0, s0>>>(pb.ids, T, pb.offs, pb.fill, pb.list);
        mmq_g<NE, 32, T_IQ4_XS>(s0, seg2(y.gate_e, y.up_e), T, NEXP, pb.mq, pb.counts, pb.offs, pb.list, 3, y.gate_e.estride, pb.gu, 1024);
        k_moe_act<<<dim3(2, T * 8), 256, 0, s0>>>(pb.gu, pb.hq);
        mmq_g<FFE, 32, T_Q4_K>(s0, seg1(y.down_e), T, NEXP, pb.hq, pb.counts, pb.offs, pb.list, 0, y.down_e.estride, pb.yp, NE);
        k_iota<<<(T + 255) / 256, 256, 0, s0>>>(pb.ilist, pb.icount, pb.ioffs, T);
        mmq_g<NE, 64, T_Q8R_ID>(s0, seg2(y.gate_s, y.up_s), T, 1, pb.mq, pb.icount, pb.ioffs, pb.ilist, 0, 0, pb.gush, 1024);
        k_moe_act<<<dim3(2, T), 256, 0, s0>>>(pb.gush, pb.hshq);
        mmq_g<FFE, 64, T_Q8R_ID>(s0, seg1(y.down_s), T, 1, pb.hshq, pb.icount, pb.ioffs, pb.ilist, 0, 0, pb.ysh, NE);
        k_moe_combine_b<<<dim3(T, NE / 256), 256, 0, s0>>>(pb.yp, pb.wts, pb.sg, pb.ysh, nullptr, pb.lo, pb.res, nullptr);
        CK(cudaStreamSynchronize(s0));
        CK(cudaMemcpy(rb.data(), pb.res, rb.size() * 4, cudaMemcpyDeviceToHost));
        double worst = 0;
        for (int t = 0; t < T; ++t) {
            CK(cudaMemcpy(res, r0.data() + (size_t)t * HCD, HCD * 4, cudaMemcpyHostToDevice));
            hc_mix<T_Q8R_ID, T_Q6_K>(s0, y.hc_fn, y.hc_fdi, y.hc_fup, res, eps, part, rstd, lo_f, mixed, mixed_q);
            router_dec((NEXP + 1 + 3) / 4, s0, y.router, y.sg, mixed, rlog, ticket, route);
            k_moe_gateup2<T_IQ4_XS, T_Q8R_ID><<<dim3(16, NUSED + 1), 256, 0, s0>>>(y.gate_e.d, y.up_e.d, y.gate_e.row_bytes,
                y.gate_e.estride, y.gate_s.d, y.up_s.d, y.gate_s.row_bytes, route, NUSED, mixed_q, h_q);
            k_moe_down2<T_Q4_K, T_Q8R_ID><<<NE / 8, 256, 0, s0>>>(y.down_e.d, y.down_e.row_bytes, y.down_e.estride, y.down_s.d,
                y.down_s.row_bytes, route, NUSED, h_q, 3, nullptr, res, lo_f + 256, nullptr);
            CK(cudaStreamSynchronize(s0));
            CK(cudaMemcpy(rd.data(), res, HCD * 4, cudaMemcpyDeviceToHost));
            double e1 = 0, n1 = 0;
            for (int i = 0; i < HCD; ++i) {
                const double dd = rd[i] - r0[(size_t)t * HCD + i], db = rb[(size_t)t * HCD + i] - r0[(size_t)t * HCD + i];
                e1 += (dd - db) * (dd - db); n1 += dd * dd;
            }
            worst = std::max(worst, sqrt(e1 / n1));
        }
        fprintf(stderr, "selftest: worst rel err MMQ MoE update %.2e\n", worst);
    }
}
void Engine::selftest(int T) { p_->selftest(T); }

// ---- launches of the cache kernels for the configured element types (on s0, the current stream)
void Engine::Impl::l_qk_prep(dim3 grid, const float* qg, const Layer& y, float* qout, const KvL& c, const int* pos_p) {
    if (cfg.kv8)
        k_qk_prep<int8_t><<<grid, 256, 0, s0>>>(qg, qg + 8192, qg + 8704, y.qn.f(), y.kn.f(), qout, (int8_t*)c.k,
                                                (int8_t*)c.v, c.ks, c.vs, pos_p, eps, rope_base, n_rot);
    else
        k_qk_prep<__half><<<grid, 256, 0, s0>>>(qg, qg + 8192, qg + 8704, y.qn.f(), y.kn.f(), qout, (__half*)c.k,
                                                (__half*)c.v, nullptr, nullptr, pos_p, eps, rope_base, n_rot);
}
void Engine::Impl::l_attn_sel(dim3 grid, const float* q, const KvL& c, const int* pos_p, const int* sel,
                              const int* nsel, float* pm_, float* pl_, float* po_) {
    if (cfg.kv8)
        k_attn_sel<int8_t><<<grid, 256, 0, s0>>>(q, (const int8_t*)c.k, (const int8_t*)c.v, c.ks, c.vs, pos_p, sel, nsel,
                                                 1.f / 16.f, pm_, pl_, po_);
    else
        k_attn_sel<__half><<<grid, 256, 0, s0>>>(q, (const __half*)c.k, (const __half*)c.v, nullptr, nullptr, pos_p, sel,
                                                 nsel, 1.f / 16.f, pm_, pl_, po_);
}
void Engine::Impl::l_qk_prep_b(int T, const float* qkv_, const Layer& y, float* qout, const KvL& c, int pos0) {
    if (cfg.kv8)
        k_qk_prep_b<int8_t><<<dim3(T, 18), 256, 0, s0>>>(qkv_, y.qn.f(), y.kn.f(), qout, (int8_t*)c.k, (int8_t*)c.v,
                                                         c.ks, c.vs, pos0, eps, rope_base, n_rot);
    else
        k_qk_prep_b<__half><<<dim3(T, 18), 256, 0, s0>>>(qkv_, y.qn.f(), y.kn.f(), qout, (__half*)c.k, (__half*)c.v,
                                                         nullptr, nullptr, pos0, eps, rope_base, n_rot);
}
void Engine::Impl::l_attn_prefill(int T, bool v2, const float* q, const KvL& c, const float* qkv_, int pos0,
                                  const int* sel, const int* nsel, float* att_) {
    if (cfg.kv8) {
        const int8_t *k = (const int8_t*)c.k, *v = (const int8_t*)c.v;
        if (v2) k_attn_prefill2<int8_t><<<dim3(T, 2), 256, 0, s0>>>(q, k, v, c.ks, c.vs, qkv_, pos0, 1.f / 16.f, sel, nsel, att_);
        else k_attn_prefill_sel<int8_t><<<dim3(16, (T + 7) / 8), 256, 0, s0>>>(q, k, v, c.ks, c.vs, qkv_, pos0, T,
                                                                              1.f / 16.f, sel, nsel, att_);
    } else {
        const __half *k = (const __half*)c.k, *v = (const __half*)c.v;
        if (v2) k_attn_prefill2<__half><<<dim3(T, 2), 256, 0, s0>>>(q, k, v, nullptr, nullptr, qkv_, pos0, 1.f / 16.f, sel,
                                                                   nsel, att_);
        else k_attn_prefill_sel<__half><<<dim3(16, (T + 7) / 8), 256, 0, s0>>>(q, k, v, nullptr, nullptr, qkv_, pos0, T,
                                                                              1.f / 16.f, sel, nsel, att_);
    }
}
void Engine::Impl::l_idx_prep(dim3 grid, const float* qraw, const float* kraw, const Layer& y, const int* pos_p,
                              __half* raw, void* pool, float* qout, bool do_pool) {
    if (cfg.pool16)
        k_idx_prep<__half><<<grid, 128, 0, s0>>>(qraw, kraw, y.iqn.f(), y.ikn.f(), eps, rope_base, n_rot, pos_p, raw,
                                                 (__half*)pool, qout, do_pool);
    else
        k_idx_prep<float><<<grid, 128, 0, s0>>>(qraw, kraw, y.iqn.f(), y.ikn.f(), eps, rope_base, n_rot, pos_p, raw,
                                                (float*)pool, qout, do_pool);
}
void Engine::Impl::l_idx_pool_v(int NT, const float* kraw, const Layer& y, const int* pos_p, const __half* raw,
                                void* pool) {
    if (cfg.pool16) k_idx_pool_v<__half><<<NT, 128, 0, s0>>>(kraw, y.ikn.f(), rope_base, n_rot, pos_p, raw, (__half*)pool);
    else k_idx_pool_v<float><<<NT, 128, 0, s0>>>(kraw, y.ikn.f(), rope_base, n_rot, pos_p, raw, (float*)pool);
}
void Engine::Impl::l_idx_pool_b(int nblk, const __half* raw, const Layer& y, int b_first, void* pool) {
    if (cfg.pool16) k_idx_pool_b<__half><<<nblk, 128, 0, s0>>>(raw, y.ikn.f(), b_first, rope_base, n_rot, (__half*)pool);
    else k_idx_pool_b<float><<<nblk, 128, 0, s0>>>(raw, y.ikn.f(), b_first, rope_base, n_rot, (float*)pool);
}
void Engine::Impl::l_qsa_score(dim3 grid, const float* q, const void* pool, const int* pos_p, float* scores, int ld) {
    if (cfg.pool16) k_qsa_score<__half><<<grid, 128, 0, s0>>>(q, (const __half*)pool, pos_p, scores, ld);
    else k_qsa_score<float><<<grid, 128, 0, s0>>>(q, (const float*)pool, pos_p, scores, ld);
}
void Engine::Impl::l_qsa_score_b(dim3 grid, const float* q, const void* pool, int pos0, int ld, float* scores) {
    if (cfg.pool16) k_qsa_score_b<__half><<<grid, 128, 0, s0>>>(q, (const __half*)pool, pos0, ld, scores);
    else k_qsa_score_b<float><<<grid, 128, 0, s0>>>(q, (const float*)pool, pos0, ld, scores);
}

// hot experts: copies on dev0 of listed experts of the dev1 layers, up to cfg.hot_mb MiB and what dev0 has free once
// every buffer (prefill's included) exists, less a margin (WDDM would spill to shared memory instead of failing).
// The list (cfg.hot_path): lines "layer expert [count]", most used first; entries of layers not on dev1 are skipped.
// The set is fixed for the engine's lifetime (the hot/cold split decides the summation grouping, so the output bits).
void Engine::Impl::load_hot() {
    if (cfg.moe_dedup != 1) throw std::runtime_error("hot experts need moe_dedup = 1");
    hot_ids.assign(n_layer, {});
    if (!pb_ready) alloc_prefill();
    CK(cudaSetDevice(cfg.dev0));
    CK(cudaDeviceSynchronize());
    size_t free0 = 0, tot0 = 0;
    CK(cudaMemGetInfo(&free0, &tot0));
    const char* me = getenv("WHIZZFER_HOT_MARGIN_MB");  // what dev0 keeps free (default 640 MiB)
    const size_t margin = (size_t)(me ? atoi(me) : 640) << 20;
    const size_t avail = free0 > margin ? free0 - margin : 0;
    const size_t budget = std::min(avail, (size_t)cfg.hot_mb << 20);
    int l1 = -1;
    for (int il = 0; il < n_layer; ++il) if (L[il].moe_dev == 1) { l1 = il; break; }
    if (l1 < 0) { fprintf(stderr, "[whizzfer] hot experts: no layer on dev1\n"); return; }
    const size_t eb = L[l1].gate_e.estride + L[l1].up_e.estride + L[l1].down_e.estride;
    const int max_n = (int)(budget / eb);
    FILE* f = fopen(cfg.hot_path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot read the hot expert list " + cfg.hot_path);
    std::vector<char> seen((size_t)n_layer * NEXP, 0);
    char line[256];
    int n = 0;
    while (n < max_n && fgets(line, sizeof line, f)) {
        int il = -1, id = -1;
        if (line[0] == '#' || sscanf(line, "%d %d", &il, &id) != 2) continue;
        if (il < 0 || il >= n_layer || id < 0 || id >= NEXP || L[il].moe_dev != 1 || seen[(size_t)il * NEXP + id]) continue;
        seen[(size_t)il * NEXP + id] = 1;
        hot_ids[il].push_back(id);
        ++n;
    }
    fclose(f);
    if (cfg.verbose)
        fprintf(stderr, "[whizzfer] hot experts: dev0 free %.0f MiB after all buffers, budget %.0f MiB -> %d experts (%.1f MiB each)\n",
                free0 / 1048576.0, budget / 1048576.0, n, eb / 1048576.0);
    if (n == 0) return;
    std::vector<int> hm((size_t)n_layer * NEXP, -1);
    for (int il = 0; il < n_layer; ++il) {
        Layer& y = L[il];
        const int k = (int)hot_ids[il].size();
        if (!k) continue;
        auto nm = [&](const char* s) { return "blk." + std::to_string(il) + "." + s; };
        const DT* src[3] = {&y.gate_e, &y.up_e, &y.down_e};
        const GgufTensor* tt[3] = {&trunk->get(nm("ffn_gate_exps.weight")), &trunk->get(nm("ffn_up_exps.weight")),
                                   &trunk->get(nm("ffn_down_exps.weight"))};
        DT* dst[3] = {&y.hot_g, &y.hot_u, &y.hot_d};
        for (int w = 0; w < 3; ++w) {
            const size_t es = src[w]->estride;
            uint8_t* p = (uint8_t*)dmalloc((size_t)k * es);
            for (int s = 0; s < k; ++s)
                CK(cudaMemcpy(p + (size_t)s * es, tt[w]->data + (size_t)hot_ids[il][s] * es, es, cudaMemcpyHostToDevice));
            *dst[w] = *src[w];  // same row layout and expert stride
            dst[w]->d = p;
            dst[w]->ne[2] = k;
        }
        for (int s = 0; s < k; ++s) hm[(size_t)il * NEXP + hot_ids[il][s]] = s;
        y.n_hot = k;
        bytes_dev[0] += (size_t)k * eb;
    }
    int* h0 = (int*)dmalloc(hm.size() * 4);
    CK(cudaMemcpy(h0, hm.data(), hm.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaSetDevice(cfg.dev1));
    int* h1 = (int*)dmalloc(hm.size() * 4);
    CK(cudaMemcpy(h1, hm.data(), hm.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());
    CK(cudaSetDevice(cfg.dev0));
    for (int il = 0; il < n_layer; ++il)
        if (L[il].n_hot) { L[il].hmap0 = h0 + (size_t)il * NEXP; L[il].hmap1 = h1 + (size_t)il * NEXP; }
    if (cfg.verbose) {
        fprintf(stderr, "[whizzfer] hot experts per dev1 layer:");
        for (int il = 0; il < n_layer; ++il) if (L[il].moe_dev == 1) fprintf(stderr, " %d", L[il].n_hot);
        fprintf(stderr, "\n");
    }
}

// --moe-test: the dedup MoE kernels on real weights (layer 0 on dev0; the first dev1 layer on dev1) with 4 tokens whose
// routes overlap: token 2 has token 0's experts in another order, token 1 shares six of them, token 3 none.
// Must hold: a token's output from a 4-token pass equals its output from a 1-token pass bit for bit; the output is close
// to the per-token kernels' (other summation grouping); with hot experts, hot (dev0) + cold (dev1) is close to all on dev1.
int Engine::Impl::moe_test() {
    constexpr int NT = NTV;  // a full verify pass (8 tokens: both halves of moe_build_uses' pairs)
    static_assert(NTV == 8, "moe_test's routes are written for 8 tokens");
    int fails = 0;
    unsigned long long rng = 777;
    auto rnd = [&]() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (double)(rng >> 11) / 9007199254740992.0; };
    auto make_routes = [&](const int (*ids)[NUSED]) {
        std::vector<MoeRoute> rt(NT);
        for (int t = 0; t < NT; ++t) {
            double s = 0; float w[NUSED];
            for (int e = 0; e < NUSED; ++e) { w[e] = (float)(0.1 + rnd()); s += w[e]; }
            for (int e = 0; e < NUSED; ++e) { rt[t].ids[e] = ids[t][e]; rt[t].w[e] = (float)(w[e] / s); }
            rt[t].shared_gate = (float)(0.3 + 0.5 * rnd());
        }
        return rt;
    };
    // tokens 4..7: experts shared with tokens 0..3 (across the halves), shared only within 4..7, and new ones
    const int ids_a[NT][NUSED] = {{3, 17, 42, 99, 128, 200, 7, 255}, {17, 3, 42, 99, 5, 201, 7, 254},
                                  {255, 7, 200, 128, 99, 42, 17, 3}, {10, 11, 12, 13, 14, 15, 16, 18},
                                  {3, 10, 60, 61, 62, 63, 254, 99}, {60, 61, 62, 63, 64, 65, 66, 67},
                                  {18, 16, 14, 12, 70, 71, 72, 73}, {100, 101, 102, 103, 104, 105, 106, 107}};
    std::vector<float> xh((size_t)NT * NE);
    for (auto& v : xh) v = (float)(rnd() * 2 - 1);
    struct Bufs { Q8 x, h; MoeRoute* rt; float *xf, *p_old, *p1, *p4, *ext; };
    auto alloc = [&](int dev) {
        CK(cudaSetDevice(dev));
        auto q8 = [](size_t K) { Q8 q; q.q = (int8_t*)dmalloc(K); q.d = (float*)dmalloc(K / 32 * 4); q.s = (float*)dmalloc(K / 32 * 4); return q; };
        Bufs b;
        b.x = q8((size_t)NT * NE); b.h = q8((size_t)NT * (NUSED + 1) * FFE);
        b.rt = (MoeRoute*)dmalloc(NT * sizeof(MoeRoute));
        b.xf = (float*)dmalloc((size_t)NT * NE * 4);
        b.p_old = (float*)dmalloc((size_t)NT * NE * 4); b.p1 = (float*)dmalloc((size_t)NT * NE * 4);
        b.p4 = (float*)dmalloc((size_t)NT * NE * 4); b.ext = (float*)dmalloc((size_t)NT * NE * 4);
        CK(cudaMemcpy(b.xf, xh.data(), xh.size() * 4, cudaMemcpyHostToDevice));
        k_quant_rows<<<dim3(NE / 256, NT), 256>>>(b.xf, NE, b.x);
        CK(cudaDeviceSynchronize());
        return b;
    };
    auto tok = [](const Q8& q, int t, size_t K) { return Q8{q.q + (size_t)t * K, q.d + (size_t)t * (K / 32), q.s + (size_t)t * (K / 32)}; };
    auto get = [](const float* d, size_t n) { std::vector<float> v(n); CK(cudaMemcpy(v.data(), d, n * 4, cudaMemcpyDeviceToHost)); return v; };
    auto rel = [](const std::vector<float>& a, const std::vector<float>& b) {
        double e = 0, n = 0;
        for (size_t i = 0; i < a.size(); ++i) { e += ((double)a[i] - b[i]) * ((double)a[i] - b[i]); n += (double)b[i] * b[i]; }
        return sqrt(e / std::max(n, 1e-30));
    };
    // gate/up output h of the 4 tokens (quants, scales, sums) as bytes; h_diff compares the used slots
    auto get_h = [&](const Q8& h) {
        const size_t nq = (size_t)NT * (NUSED + 1) * FFE, nb = nq / 32;
        std::vector<uint8_t> v(nq + 8 * nb);
        CK(cudaMemcpy(v.data(), h.q, nq, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(v.data() + nq, h.d, nb * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(v.data() + nq + 4 * nb, h.s, nb * 4, cudaMemcpyDeviceToHost));
        return v;
    };
    auto h_diff = [&](const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, bool shared) {
        const size_t nq = (size_t)NT * (NUSED + 1) * FFE, nb = nq / 32;
        const int ns = NUSED + (shared ? 1 : 0);
        int n = 0;
        for (int t = 0; t < NT; ++t)
            for (int e = 0; e < ns; ++e) {
                const size_t sl = (size_t)t * (NUSED + 1) + e;
                for (size_t i = 0; i < (size_t)FFE; ++i) n += a[sl * FFE + i] != b[sl * FFE + i];
                for (size_t i = 0; i < 64; ++i) {
                    n += a[nq + sl * 64 + i] != b[nq + sl * 64 + i];
                    n += a[nq + 4 * nb + sl * 64 + i] != b[nq + 4 * nb + sl * 64 + i];
                }
            }
        return n;
    };
    auto ndiff = [](const std::vector<float>& a, const std::vector<float>& b) {
        int n = 0;
        for (size_t i = 0; i < a.size(); ++i) n += memcmp(&a[i], &b[i], 4) != 0;
        return n;
    };
    // the per-token kernels against the dedup kernels on one card; mode 3 (routed + shared) on dev0, 1 on dev1
    auto check = [&](int dev, cudaStream_t st, const Layer& y, int mode, const char* what, const std::vector<MoeRoute>& rt) {
        Bufs b = alloc(dev);
        CK(cudaMemcpy(b.rt, rt.data(), NT * sizeof(MoeRoute), cudaMemcpyHostToDevice));
        const bool sh = mode & 2;
        k_moe_gateup2<T_IQ4_XS, T_Q8R_ID><<<dim3(16, NUSED + (sh ? 1 : 0), NT), 256, 0, st>>>(y.gate_e.d, y.up_e.d,
            y.gate_e.row_bytes, y.gate_e.estride, y.gate_s.d, y.up_s.d, y.gate_s.row_bytes, b.rt, NUSED, b.x, b.h);
        k_moe_down2<T_Q4_K, T_Q8R_ID><<<dim3(NE / 8, NT), 256, 0, st>>>(y.down_e.d, y.down_e.row_bytes, y.down_e.estride,
            y.down_s.d, y.down_s.row_bytes, b.rt, NUSED, b.h, mode, nullptr, nullptr, nullptr, b.p_old);
        CK(cudaStreamSynchronize(st));
        const auto h_old = get_h(b.h);
        for (int t = 0; t < NT; ++t) {
            const Q8 ht = tok(b.h, t, (size_t)(NUSED + 1) * FFE);
            gu_d(st, y, false, b.rt + t, 1, mode, nullptr, 0, tok(b.x, t, NE), ht);
            dn_d(st, y, false, b.rt + t, 1, mode, nullptr, 0, ht, nullptr, nullptr, nullptr, b.p1 + (size_t)t * NE);
        }
        gu_d(st, y, false, b.rt, NT, mode, nullptr, 0, b.x, b.h);
        CK(cudaStreamSynchronize(st));
        const int hd = h_diff(h_old, get_h(b.h), sh);
        dn_d(st, y, false, b.rt, NT, mode, nullptr, 0, b.h, nullptr, nullptr, nullptr, b.p4);
        CK(cudaStreamSynchronize(st));
        CK(cudaGetLastError());
        const auto po = get(b.p_old, (size_t)NT * NE), p1 = get(b.p1, (size_t)NT * NE), p4 = get(b.p4, (size_t)NT * NE);
        const int nd = ndiff(p1, p4);
        const double r = rel(p4, po);
        printf("moe test, %-28s: %d-token pass vs 1-token passes: %d of %d values differ; vs per-token kernels: rel err %.2e\n",
               what, NT, nd, NT * NE, r);
        printf("moe test, %-28s: gate/up output: %d bytes differ from the per-token kernel\n", what, hd);
        if (nd || hd || !(r < 1e-5)) ++fails;
        CK(cudaSetDevice(cfg.dev0));
    };
    const std::vector<MoeRoute> rt_a = make_routes(ids_a);
    check(cfg.dev0, s0, L[0], 3, "layer 0 (dev0), 3 overlaps", rt_a);
    int l1 = -1;
    for (int il = 0; il < n_layer; ++il) if (L[il].moe_dev == 1) { l1 = il; break; }
    if (l1 >= 0) check(cfg.dev1, s1, L[l1], 1, "first dev1 layer, routed", rt_a);
    // hot split on a dev1 layer with hot experts: tokens mixing hot and cold experts
    int lh = -1;
    for (int il = 0; il < n_layer; ++il) if (L[il].n_hot >= 4) { lh = il; break; }
    if (lh >= 0) {
        const Layer& y = L[lh];
        const std::vector<int>& hi = hot_ids[lh];
        std::vector<int> cold;
        for (int id = 0; id < NEXP && (int)cold.size() < 12; ++id)
            if (std::find(hi.begin(), hi.end(), id) == hi.end()) cold.push_back(id);
        const int H = (int)std::min<size_t>(hi.size(), 8);
        int ids_h[NT][NUSED];
        for (int e = 0; e < NUSED; ++e) {
            ids_h[0][e] = e < 4 ? hi[e % H] : cold[e - 4];                 // 4 hot, 4 cold
            ids_h[1][e] = e < 2 ? hi[(e + 1) % H] : cold[(e + 2) % 12];    // overlaps token 0
            ids_h[2][e] = ids_h[0][NUSED - 1 - e];                          // token 0's experts reversed
            ids_h[3][e] = e < H ? hi[e] : cold[4 + e];                      // mostly hot
        }
        for (int e = 0; e < NUSED; ++e) {
            ids_h[4][e] = ids_h[1][NUSED - 1 - e];                          // token 1's experts reversed
            ids_h[5][e] = e < 4 ? cold[(e + 5) % 12] : hi[e % H];           // cold first
            ids_h[6][e] = ids_h[0][e];                                      // = token 0
            ids_h[7][e] = ids_h[3][(e + 3) % NUSED];                        // token 3 rotated
        }
        // ids within a token must be distinct
        for (int t = 0; t < NT; ++t)
            for (int a = 0; a < NUSED; ++a)
                for (int c = a + 1; c < NUSED; ++c)
                    if (ids_h[t][a] == ids_h[t][c]) ids_h[t][c] = cold[11 - (c % 4)];
        const std::vector<MoeRoute> rt_h = make_routes(ids_h);
        Bufs b1 = alloc(cfg.dev1);
        Bufs b0 = alloc(cfg.dev0);
        CK(cudaSetDevice(cfg.dev1));
        CK(cudaMemcpy(b1.rt, rt_h.data(), NT * sizeof(MoeRoute), cudaMemcpyHostToDevice));
        CK(cudaSetDevice(cfg.dev0));
        CK(cudaMemcpy(b0.rt, rt_h.data(), NT * sizeof(MoeRoute), cudaMemcpyHostToDevice));
        // run(n): n-token passes over all 4 tokens; hot: dev1 cold part + dev0 hot + shared, else dev1 all + dev0 shared
        auto run = [&](bool hot, int n, float* out0) {
            for (int t0 = 0; t0 < NT; t0 += n) {
                CK(cudaSetDevice(cfg.dev1));
                const Q8 h1 = tok(b1.h, t0, (size_t)(NUSED + 1) * FFE);
                gu_d(s1, y, false, b1.rt + t0, n, 1, y.hmap1, hot ? 2 : 0, tok(b1.x, t0, NE), h1);
                dn_d(s1, y, false, b1.rt + t0, n, 1, y.hmap1, hot ? 2 : 0, h1, nullptr, nullptr, nullptr, b1.p1 + (size_t)t0 * NE);
                CK(cudaStreamSynchronize(s1));
                CK(cudaSetDevice(cfg.dev0));
                CK(cudaMemcpy(b0.ext + (size_t)t0 * NE, b1.p1 + (size_t)t0 * NE, (size_t)n * NE * 4, cudaMemcpyDefault));
                const Q8 h0 = tok(b0.h, t0, (size_t)(NUSED + 1) * FFE);
                gu_d(s0, y, true, b0.rt + t0, n, hot ? 3 : 2, y.hmap0, 1, tok(b0.x, t0, NE), h0);
                dn_d(s0, y, true, b0.rt + t0, n, (hot ? 3 : 2) | 4, y.hmap0, 1, h0, b0.ext + (size_t)t0 * NE, nullptr,
                     nullptr, out0 + (size_t)t0 * NE);
                CK(cudaStreamSynchronize(s0));
            }
            CK(cudaGetLastError());
        };
        run(false, NT, b0.p_old);
        run(true, 1, b0.p1);
        run(true, NT, b0.p4);
        const auto ref = get(b0.p_old, (size_t)NT * NE), p1 = get(b0.p1, (size_t)NT * NE), p4 = get(b0.p4, (size_t)NT * NE);
        const int nd = ndiff(p1, p4);
        const double r = rel(p4, ref);
        printf("moe test, layer %d hot split (%d hot): %d-token pass vs 1-token passes: %d of %d values differ; vs no split: rel err %.2e\n",
               lh, y.n_hot, NT, nd, NT * NE, r);
        if (nd || !(r < 1e-5)) ++fails;
    } else {
        printf("moe test: no dev1 layer with 4+ hot experts loaded, hot split not tested\n");
    }
    printf(fails ? "MOE TEST FAILED (%d)\n" : "moe test passed\n", fails);
    return fails ? 3 : 0;
}


// grouped-MoE timing with the routing of the last prefill chunk (layer 0 weights), and with every expert empty
void Engine::Impl::bench_moe(int T) {
    CK(cudaSetDevice(cfg.dev0));
    Layer& y = L[0];
    auto run = [&] {
        mmq_g<NE, 32, T_IQ4_XS>(s0, seg2(y.gate_e, y.up_e), T, NEXP, pb.mq, pb.counts, pb.offs, pb.list, 3, y.gate_e.estride, pb.gu, 1024);
        mmq_g<FFE, 32, T_Q4_K>(s0, seg1(y.down_e), T, NEXP, pb.hq, pb.counts, pb.offs, pb.list, 0, y.down_e.estride, pb.yp, NE);
    };
    auto gu_only = [&] { mmq_g<NE, 32, T_IQ4_XS>(s0, seg2(y.gate_e, y.up_e), T, NEXP, pb.mq, pb.counts, pb.offs, pb.list, 3, y.gate_e.estride, pb.gu, 1024); };
    auto dn_only = [&] { mmq_g<FFE, 32, T_Q4_K>(s0, seg1(y.down_e), T, NEXP, pb.hq, pb.counts, pb.offs, pb.list, 0, y.down_e.estride, pb.yp, NE); };
    std::vector<int> cnt(256);
    CK(cudaMemcpy(cnt.data(), pb.counts, 1024, cudaMemcpyDeviceToHost));
    int tot = 0, mx = 0; for (int c : cnt) { tot += c; mx = std::max(mx, c); }
    fprintf(stderr, "bench_moe: T=%d pairs %d (max per expert %d)\n", T, tot, mx);
    fprintf(stderr, "  real routing:  gate/up %.3f ms  down %.3f ms  both %.3f ms\n", time_us(s0, gu_only, 5) / 1000, time_us(s0, dn_only, 5) / 1000, time_us(s0, run, 5) / 1000);
    std::vector<int> saved = cnt;
    CK(cudaMemset(pb.counts, 0, 1024)); CK(cudaDeviceSynchronize());
    fprintf(stderr, "  all empty:     gate/up %.3f ms  down %.3f ms\n", time_us(s0, gu_only, 5) / 1000, time_us(s0, dn_only, 5) / 1000);
    CK(cudaMemcpy(pb.counts, saved.data(), 1024, cudaMemcpyHostToDevice));
}
void Engine::bench_moe(int T) { p_->bench_moe(T); }

// ------------------------------------------------------------------ MTP head and verify passes
void Engine::Impl::load_mtp() {
    if (!trunk->find("blk.40.nextn.eh_proj.weight")) throw std::runtime_error("this GGUF has no MTP block (blk.40)");
    Layer& y = M;
    auto nm = [](const char* s) { return std::string("blk.40.") + s; };
    y.hc_an = upload(nm("hc_attn_norm.weight"), 0);
    y.hc_adi = upload(nm("hc_attn_down_inject.weight"), 0);
    y.hc_aup = upload(nm("hc_attn_up.weight"), 0);
    y.hc_fn = upload(nm("hc_ffn_norm.weight"), 0);
    y.hc_fdi = upload(nm("hc_ffn_down_inject.weight"), 0);
    y.hc_fup = upload(nm("hc_ffn_up.weight"), 0);
    y.wq = upload(nm("attn_q.weight"), 0);
    y.wk = upload(nm("attn_k.weight"), 0);
    y.wv = upload(nm("attn_v.weight"), 0);
    y.wo = upload(nm("attn_output.weight"), 0);
    y.qn = upload(nm("attn_q_norm.weight"), 0);
    y.kn = upload(nm("attn_k_norm.weight"), 0);
    y.iq = upload(nm("indexer.q_proj.weight"), 0);
    y.ik = upload(nm("indexer.k_proj.weight"), 0);
    y.iqn = upload(nm("indexer.q_norm.weight"), 0);
    y.ikn = upload(nm("indexer.k_norm.weight"), 0);
    y.router = upload(nm("ffn_gate_inp.weight"), 0);
    y.sg = upload(nm("ffn_gate_inp_shexp.weight"), 0);
    if (g_router16) bf16_exact_pair(y.router, y.sg, bytes_dev[0]);
    y.gate_s = upload(nm("ffn_gate_shexp.weight"), 0);
    y.up_s = upload(nm("ffn_up_shexp.weight"), 0);
    y.down_s = upload(nm("ffn_down_shexp.weight"), 0);
    y.gate_e = upload(nm("ffn_gate_exps.weight"), 0);
    y.up_e = upload(nm("ffn_up_exps.weight"), 0);
    y.down_e = upload(nm("ffn_down_exps.weight"), 0);
    m_eh = upload(nm("nextn.eh_proj.weight"), 0);
    m_enorm = upload(nm("nextn.enorm.weight"), 0);
    m_hnorm = upload(nm("nextn.hnorm.weight"), 0);
    m_hhn = upload(nm("nextn.hc_head_norm.weight"), 0);
    m_hhd = upload(nm("nextn.hc_head_down.weight"), 0);
    m_hhu = upload(nm("nextn.hc_head_up.weight"), 0);
    for (const DT* t : {&y.hc_adi, &y.hc_aup, &y.hc_fdi, &y.hc_fup, &y.wq, &y.wk, &y.wv, &y.wo, &y.gate_s, &y.up_s, &y.down_s,
                        &y.gate_e, &y.up_e, &y.down_e, &m_eh, &m_hhd, &m_hhu})
        if (t->type != T_Q5_K) throw std::runtime_error("MTP block: expected Q5_K weights (this build)");
    if ((y.router.type != T_F32 && y.router.type != T_BF16) || y.iq.type != T_BF16 || y.ik.type != T_BF16 || m_hhd.ne[1] != 256)
        throw std::runtime_error("MTP block: unexpected router/indexer/head types");
    draft_vocab = cfg.draft_vocab > 0 ? std::min(cfg.draft_vocab, n_vocab) : n_vocab;
    // The end tokens (<|endoftext|> 248044, <|im_end|> 248046) are never drafted: an accepted drafted end would be fed
    // with the drafts after it, so the caller's sequence would run past the reply and a server could not reuse the
    // conversation's cache next turn. An end still comes as the verify pass's own token. Output is unchanged
    // (drafts only decide how many tokens a pass commits).
    const int end_lo = 248044;
    auto is_end = [](long long t) { return t == 248044 || t == 248046; };
    std::vector<int> ids;
    if (!cfg.draft_ids.empty()) {  // the drafts score the listed ids (the first draft_vocab of them)
        FILE* f = fopen(cfg.draft_ids.c_str(), "rb");
        if (!f) throw std::runtime_error("cannot open the draft ids file " + cfg.draft_ids);
        // ids separated by commas / white space; "a-b" = a, a+1, .., b; lines starting with '#' are comments
        std::vector<char> seen(n_vocab, 0);
        long long v = 0, lo = -1; bool in = false, cmt = false; int c;
        auto add = [&](long long a, long long b) {
            if (a < 0 || b >= n_vocab || a > b) { fclose(f); throw std::runtime_error("draft ids: bad id or range"); }
            for (long long i = a; i <= b; ++i) if (!seen[i] && !is_end(i)) { seen[i] = 1; ids.push_back((int)i); }
        };
        while (true) {
            c = fgetc(f);
            if (cmt) { if (c == '\n' || c == EOF) cmt = false; else continue; }
            if (c >= '0' && c <= '9') { v = v * 10 + (c - '0'); in = true; continue; }
            if (in && c == '-') { lo = v; v = 0; in = false; continue; }
            if (in) { add(lo >= 0 ? lo : v, v); v = 0; in = false; lo = -1; }
            else if (lo >= 0) { fclose(f); throw std::runtime_error("draft ids: open range"); }
            if (c == '#') cmt = true;
            if (c == EOF) break;
        }
        fclose(f);
        if (ids.empty()) throw std::runtime_error("draft ids: no ids in " + cfg.draft_ids);
        if (cfg.draft_vocab > 0 && (int)ids.size() > cfg.draft_vocab) ids.resize(cfg.draft_vocab);
    } else if (draft_vocab > end_lo) {  // the first draft_vocab ids reach the end tokens: list them without the ends
        for (int i = 0; i < draft_vocab; ++i) if (!is_end(i)) ids.push_back(i);
    }
    if (!ids.empty()) {
        draft_vocab = (int)ids.size();
        CK(cudaSetDevice(cfg.dev0));  // with the LM head
        dmap = (int*)dmalloc(ids.size() * 4);
        CK(cudaMemcpy(dmap, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
        if (cfg.verbose)
            fprintf(stderr, "[whizzfer] draft vocabulary: %d ids from %s (end tokens left out)\n", draft_vocab,
                    cfg.draft_ids.empty() ? "the first ids" : cfg.draft_ids.c_str());
    }
    mtp_on = true;
}

// the draft rows' head: a Q4_0 copy of the LM head's first draft_vocab rows (g_dhead). Made once every buffer (prefill's
// included) exists, and only if the main GPU then keeps the hot experts' margin free (WHIZZFER_HOT_MARGIN_MB, 640 MiB)
void Engine::Impl::make_dhead() {
    if (!g_dhead || !mtp_on || output.type != T_Q6_K || output.ne[0] != NE) return;
    if (!pb_ready) alloc_prefill();
    CK(cudaSetDevice(cfg.dev0));
    CK(cudaDeviceSynchronize());
    size_t free0 = 0, tot0 = 0;
    CK(cudaMemGetInfo(&free0, &tot0));
    const char* me = getenv("WHIZZFER_HOT_MARGIN_MB");
    const size_t margin = (size_t)(me ? atoi(me) : 640) << 20;
    const size_t rb = (size_t)NE / 32 * 18, need = rb * draft_vocab;
    if (free0 < need + margin) {
        if (cfg.verbose) fprintf(stderr, "[whizzfer] draft head: no room for the Q4_0 copy (%.0f MiB free); drafts use the LM head\n",
                                 free0 / 1048576.0);
        return;
    }
    void* d = dmalloc(need);
    k_make_q4_0<T_Q6_K><<<(draft_vocab + 7) / 8, 256>>>(output.d, output.row_bytes, draft_vocab, NE, (uint8_t*)d, dmap);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    dhead.d = (const uint8_t*)d; dhead.type = T_Q4_0; dhead.ne[0] = NE; dhead.ne[1] = draft_vocab; dhead.row_bytes = (int)rb;
    bytes_dev[0] += need;
    if (cfg.verbose) fprintf(stderr, "[whizzfer] draft head: Q4_0 copy of %d LM head rows (%.0f MB)\n", draft_vocab, need / 1e6);
}

// the sketched draft head (g_dsketch), unless the Q4_0 copy was made: 260 bytes a draft row (sign bits + mean |w|) plus
// the coarse logits, made only if the main GPU keeps WHIZZFER_DSKETCH_MARGIN_MB (96 MiB) free after it
// LM head on both cards: copy rows [r0, n_vocab) to dev1, check that dev1 scores them bit for bit as dev0 does (decode
// and verify GEMVs) and that k_lms_topk returns the exact top LMS_K keys; any difference leaves it off
void Engine::Impl::setup_lms() {
    if (g_lms <= 0 || !n_remote) return;
    const int r0 = std::min(g_lms, n_vocab - 4096), n1 = n_vocab - r0, rb = output.row_bytes;
    const size_t wb = (size_t)n1 * rb, need = wb + (size_t)NTV * n1 * 4 + (size_t)NTV * NE * 2 + (8u << 20);
    size_t margin = 128u << 20;
    if (const char* m = getenv("WHIZZFER_LMS_MARGIN_MB")) margin = (size_t)atoi(m) << 20;
    CK(cudaSetDevice(cfg.dev1));
    size_t fr = 0, tot = 0;
    CK(cudaMemGetInfo(&fr, &tot));
    if (fr < need + margin) {
        CK(cudaSetDevice(cfg.dev0));
        if (cfg.verbose) fprintf(stderr, "[whizzfer] LM head on both cards: no room on dev1 (%.0f MiB free)\n", fr / 1048576.0);
        return;
    }
    lms_w = (uint8_t*)dmalloc(wb);
    lms_lg = (float*)dmalloc((size_t)NTV * n1 * 4);
    lms_cnt = (unsigned int*)dmalloc(16);
    lms_x.q = (int8_t*)dmalloc((size_t)NTV * NE); lms_x.d = (float*)dmalloc(NTV * NE / 32 * 4); lms_x.s = (float*)dmalloc(NTV * NE / 32 * 4);
    lms_route = (MoeRoute*)dmalloc(NTV * sizeof(MoeRoute));
    unsigned int* tstep = (unsigned int*)dmalloc(16);
    CK(cudaSetDevice(cfg.dev0));
    CK(cudaMemcpyPeer(lms_w, cfg.dev1, output.d + (size_t)r0 * rb, cfg.dev0, wb));
    CK(cudaHostAlloc(&lms_slot, sizeof(XchSlotV), cudaHostAllocPortable | cudaHostAllocMapped));
    memset(lms_slot, 0, sizeof(XchSlotV));
    bytes_dev[1] += wb;
    lms_r0 = r0;
    // test input: NTV tokens of pseudo-random Q8 blocks
    const int NT = 4;
    std::vector<int8_t> hq((size_t)NT * NE);
    std::vector<float> hd(NT * NE / 32), hs(NT * NE / 32);
    uint32_t sd = 1234567u;
    auto rnd = [&] { sd = sd * 1664525u + 1013904223u; return sd >> 8; };
    for (auto& v : hq) v = (int8_t)((int)(rnd() % 255) - 127);
    for (size_t b = 0; b < hd.size(); ++b) {
        hd[b] = 1e-3f * (1 + rnd() % 100);
        float s = 0.f;
        for (int i = 0; i < 32; ++i) s += hq[b * 32 + i] * hd[b];
        hs[b] = s;
    }
    auto put = [&](const Q8& x) {
        CK(cudaMemcpy(x.q, hq.data(), hq.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(x.d, hd.data(), hd.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(x.s, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice));
    };
    Q8 x0;
    x0.q = (int8_t*)dmalloc((size_t)NT * NE); x0.d = (float*)dmalloc(NT * NE / 32 * 4); x0.s = (float*)dmalloc(NT * NE / 32 * 4);
    float* y0 = (float*)dmalloc((size_t)NT * n_vocab * 4);
    put(x0);
    size_t bad = 0, keybad = 0;
    std::vector<float> a((size_t)NT * n_vocab), b((size_t)NT * n1);
    for (int mode = 0; mode < 2; ++mode) {  // 0: decode GEMV (1 token), 1: verify GEMV (NT tokens)
        const int nt = mode ? NT : 1;
        if (mode) gemvq_v<NE, T_Q6_K>(s0, seg1(output), nt, x0, OutStoreV{y0, n_vocab, 1.f});
        else gemvq<NE, T_Q6_K>(s0, seg1(output), x0, OutStore{y0, 1.f});
        CK(cudaStreamSynchronize(s0));
        CK(cudaMemcpy(a.data(), y0, (size_t)nt * n_vocab * 4, cudaMemcpyDeviceToHost));
        CK(cudaSetDevice(cfg.dev1));
        put(lms_x);
        if (mode) gemvq_v<NE, T_Q6_K>(s1, lms_seg1(), nt, lms_x, OutStoreV{lms_lg, n1, 1.f});
        else gemvq<NE, T_Q6_K>(s1, lms_seg1(), lms_x, OutStore{lms_lg, 1.f});
        CK(cudaMemsetAsync(tstep, 0, 16, s1));
        k_lms_topk<<<nt, 1024, 0, s1>>>(lms_lg, n1, n1, r0, lms_slot, tstep, LMS_IL, nt, lms_cnt);
        CK(cudaStreamSynchronize(s1));
        CK(cudaMemcpy(b.data(), lms_lg, (size_t)nt * n1 * 4, cudaMemcpyDeviceToHost));
        CK(cudaSetDevice(cfg.dev0));
        for (int t = 0; t < nt; ++t) {
            bad += memcmp(a.data() + (size_t)t * n_vocab + r0, b.data() + (size_t)t * n1, (size_t)n1 * 4) != 0;
            // the exact top LMS_K keys of the token's dev1 rows
            std::vector<unsigned long long> ks(n1);
            for (int i = 0; i < n1; ++i) {
                unsigned int u;
                memcpy(&u, &b[(size_t)t * n1 + i], 4);
                u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
                ks[i] = ((unsigned long long)u << 32) | (0xFFFFFFFFu - (unsigned)(r0 + i));
            }
            std::partial_sort(ks.begin(), ks.begin() + LMS_K, ks.end(), std::greater<unsigned long long>());
            const unsigned long long* got = (const unsigned long long*)lms_slot->out + (size_t)t * LMS_K;
            for (int j = 0; j < LMS_K; ++j) keybad += got[j] != ks[j];
        }
        if (lms_slot->seq_out != (unsigned)LMS_IL + 1u) ++keybad;
    }
    memset(lms_slot, 0, sizeof(XchSlotV));
    CK(cudaFree(x0.q)); CK(cudaFree(x0.d)); CK(cudaFree(x0.s)); CK(cudaFree(y0));
    if (bad || keybad) {
        fprintf(stderr, "[whizzfer] LM head on both cards: OFF, the second card differs (%zu token rows, %zu keys)\n", bad, keybad);
        lms_r0 = 0;
        return;
    }
    lms_now = true;
    if (cfg.verbose)
        fprintf(stderr, "[whizzfer] LM head on both cards: rows 0-%d here, %d-%d on dev1 (%.0f MB, bit-identical, top %d keys)\n",
                r0 - 1, r0, n_vocab - 1, wb / 1e6, LMS_K);
}

void Engine::Impl::make_dsketch() {
    if (output.type != T_Q6_K || output.ne[0] != NE) return;
    const bool dr = g_dsketch && mtp_on && !dhead.d, full = g_lsk > 0.f || g_lsk_probe;
    if (!dr && !full) return;
    CK(cudaSetDevice(cfg.dev0));
    CK(cudaDeviceSynchronize());
    size_t free0 = 0, tot0 = 0;
    CK(cudaMemGetInfo(&free0, &tot0));
    const char* me = getenv("WHIZZFER_DSKETCH_MARGIN_MB");
    const size_t margin = (size_t)(me ? atoi(me) : 96) << 20;
    const int srows = full ? n_vocab : draft_vocab;  // full: every row in token order, the draft rows through dmap
    const size_t need = (size_t)srows * (NE / 8 + 4) + (dr ? (size_t)draft_vocab * 4 + 64 : 0) +
                        (full ? 64 + (g_lsk_probe ? (size_t)NTV * n_vocab * 4 + 64 + LSK_NST * 8 : 0) : 0);
    if (free0 < need + margin) {
        fprintf(stderr, "[whizzfer] %s: no room for the sketch (%.0f MiB free)\n", full ? "LM head" : "draft head",
                free0 / 1048576.0);
        return;
    }
    uint32_t* bits = (uint32_t*)dmalloc((size_t)srows * (NE / 8));
    float* scale = (float*)dmalloc((size_t)srows * 4);
    k_make_sketch<T_Q6_K><<<(srows + 7) / 8, 256>>>(output.d, output.row_bytes, srows, NE, full ? nullptr : dmap, bits, scale);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    int sms = 0;
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, cfg.dev0));
    dsk_grid = sms;
    if (dr) {
        dsk_bits = bits;
        dsk_scale = scale;
        dsk_map = full ? dmap : nullptr;
        dsk_coarse = (float*)dmalloc((size_t)draft_vocab * 4);
        dsk_max = (unsigned int*)dmalloc(64);
    }
    if (full) {
        lsk_bits = bits;
        lsk_scale = scale;
        lsk_on = g_lsk > 0.f;
        lsk_max = (unsigned int*)dmalloc(64);
        if (g_lsk_probe) {
            lsk_scr = (float*)dmalloc((size_t)NTV * n_vocab * 4);
            lsk_best = (unsigned long long*)dmalloc(64);
            lsk_st = (unsigned long long*)dmalloc(LSK_NST * 8);
        }
    }
    bytes_dev[0] += need;
    if (cfg.verbose && dr)
        fprintf(stderr, "[whizzfer] draft head: 1-bit sketch of %d LM head rows, exact rows within %.1f of its maximum\n",
                draft_vocab, g_dsk_delta);
    if (full)
        fprintf(stderr, "[whizzfer] LM head: 1-bit sketch of all %d rows (%.0f MB); %s\n", n_vocab, need / 1e6,
                g_lsk_probe ? "PROBE (the exact head decides)" : "greedy argmax over the rows within the delta (NOT exact)");
}

void Engine::Impl::lsk_coarse(int NT, const Q8& in, float* lg) {
    CK(cudaMemsetAsync(lsk_max, 0, NTV * 4, s0));
    const int g = dsk_grid * (NT <= 2 ? 4 : NT <= 4 ? 2 : 1);
    const uint2* b = (const uint2*)lsk_bits;
    const size_t ld = (size_t)n_vocab;
    switch (NT) {
        case 1: k_sketch_coarse_n<1><<<g, 256, 0, s0>>>(b, lsk_scale, n_vocab, in, lg, ld, lsk_max); break;
        case 2: k_sketch_coarse_n<2><<<g, 256, 0, s0>>>(b, lsk_scale, n_vocab, in, lg, ld, lsk_max); break;
        case 3: k_sketch_coarse_n<3><<<g, 256, 0, s0>>>(b, lsk_scale, n_vocab, in, lg, ld, lsk_max); break;
        case 4: k_sketch_coarse_n<4><<<g, 256, 0, s0>>>(b, lsk_scale, n_vocab, in, lg, ld, lsk_max); break;
        case 5: k_sketch_coarse_n<5><<<g, 256, 0, s0>>>(b, lsk_scale, n_vocab, in, lg, ld, lsk_max); break;
        case 6: k_sketch_coarse_n<6><<<g, 256, 0, s0>>>(b, lsk_scale, n_vocab, in, lg, ld, lsk_max); break;
        case 7: k_sketch_coarse_n<7><<<g, 256, 0, s0>>>(b, lsk_scale, n_vocab, in, lg, ld, lsk_max); break;
        default: k_sketch_coarse_n<8><<<g, 256, 0, s0>>>(b, lsk_scale, n_vocab, in, lg, ld, lsk_max); break;
    }
    static_assert(NTV == 8, "lsk_coarse dispatches 1..8 tokens");
}
void Engine::Impl::lsk_fix(int NT, const Q8& in, float* lg, float delta, unsigned long long* bst) {
    k_sketch_fix_n<NE, T_Q6_K><<<dim3(dsk_grid * 2, NT), 256, 0, s0>>>(output.d, output.row_bytes, n_vocab, in, lg,
                                                                      (size_t)n_vocab, lsk_max, delta, bst);
}
void Engine::Impl::lsk_probe(int NT, const Q8& in, const unsigned long long* bst) {
    lsk_coarse(NT, in, lsk_scr);
    k_lsk_stats<<<NT, 1024, 0, s0>>>(lsk_scr, (size_t)n_vocab, n_vocab, lsk_max, bst, lsk_st);
    CK(cudaMemsetAsync(lsk_best, 0, NTV * 8, s0));
    lsk_fix(NT, in, lsk_scr, g_lsk_pd, lsk_best);
    k_lsk_cmp<<<1, 32, 0, s0>>>(bst, lsk_best, NT, lsk_st);
}

// for each layer whose experts are on dev1: the next layer's weights (the head's after the last layer) in the order its
// kernels read them, up to g_pf_mb MB, for k_l2_touch during the wait
void Engine::Impl::build_pf() {
    pf_next.assign(n_layer, PfList{});
    pf_next_v.assign(n_layer, PfList{});
    if ((g_pf_mb <= 0 && g_pf_mb_v <= 0) || !n_remote) return;
    CK(cudaSetDevice(cfg.dev0));
    int sms = 0;
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, cfg.dev0));
    pf_grid = 2 * sms;
    pf_sink = (unsigned int*)dmalloc(16);
    for (int il = 0; il < n_layer; ++il) {
        if (L[il].moe_dev == 0) continue;
        std::vector<const DT*> ts;
        if (il + 1 < n_layer) {
            const Layer& z = L[il + 1];
            ts = {&z.hc_adi, &z.hc_aup};
            if (z.recur) ts.insert(ts.end(), {&z.qkvz, &z.ba, &z.ssm_out});
            else ts.insert(ts.end(), {&z.wq, &z.wk, &z.wv, &z.iq, &z.ik, &z.wo});
            ts.insert(ts.end(), {&z.hc_fdi, &z.hc_fup, &z.router, &z.gate_s, &z.up_s, &z.down_s});
        } else {
            ts = {&out_hc_down, &out_hc_up, &output};
        }
        for (int v = 0; v < 2; ++v) {
            PfList& pl = (v ? pf_next_v : pf_next)[il];
            size_t left = (size_t)(v ? g_pf_mb_v : g_pf_mb) << 20;
            for (const DT* t : ts) {
                if (!t->d || pl.cnt == PF_MAX || left < 4096) break;
                const size_t n = std::min((size_t)t->row_bytes * t->ne[1] * t->ne[2], left);
                pl.p[pl.cnt] = t->d; pl.n[pl.cnt] = (unsigned int)n; ++pl.cnt;
                left -= n;
            }
        }
    }
    if (cfg.verbose)
        fprintf(stderr, "[whizzfer] L2 prefetch during the dev1 wait: up to %d MB of the next layer (verify passes: %d MB)\n",
                g_pf_mb, g_pf_mb_v);
}
void Engine::Impl::build_bpf() {
    bpf_a.assign(n_layer, PfList{}); bpf_b.assign(n_layer, PfList{}); bpf_c.assign(n_layer, PfList{});
    CK(cudaSetDevice(cfg.dev0));
    int major = 0;
    CK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, cfg.dev0));
    if ((!g_bpf && !g_bpf_v) || major < 9) { g_bpf = g_bpf_v = false; return; }
    CK(cudaStreamCreateWithFlags(&spf, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&ev_pf, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ev_pfj, cudaEventDisableTiming));
    auto fill = [](PfList& pl, std::initializer_list<const DT*> ts, size_t cap) {
        for (const DT* t : ts) {
            if (!t->d || pl.cnt == PF_MAX || cap < 4096) break;
            const size_t n = std::min((size_t)t->row_bytes * t->ne[1] * t->ne[2], cap);
            pl.p[pl.cnt] = t->d; pl.n[pl.cnt] = (unsigned int)n; ++pl.cnt;
            cap -= n;
        }
    };
    const size_t CAP = (size_t)g_bpf_mb << 20;
    for (int il = 0; il < n_layer; ++il) {
        const Layer& y = L[il];
        if (!(g_bpf_sel & 1)) {}
        else if (y.recur) fill(bpf_a[il], {&y.qkvz, &y.ba}, CAP);
        else fill(bpf_a[il], {&y.wq, &y.wk, &y.wv, &y.iq, &y.ik}, CAP);
        if (g_bpf_sel & 2) fill(bpf_b[il], {y.recur ? &y.ssm_out : &y.wo, &y.hc_fdi, &y.hc_fup, &y.router, &y.gate_s, &y.up_s, &y.down_s}, CAP);
        // 8: list B goes on with the FFN-side mixing weights (whole), 16: the router, 32: the shared expert, after the
        // output projection's head (the list above stops inside the output projection at 4 MB)
        if ((g_bpf_sel & 2) && (g_bpf_sel & 8)) fill(bpf_b[il], {&y.hc_fdi, &y.hc_fup}, 64u << 20);
        if ((g_bpf_sel & 2) && (g_bpf_sel & 16)) fill(bpf_b[il], {&y.router}, 64u << 20);
        if ((g_bpf_sel & 2) && (g_bpf_sel & 32)) fill(bpf_b[il], {&y.gate_s, &y.up_s, &y.down_s}, 64u << 20);
        if (!(g_bpf_sel & 4)) {}
        else if (il + 1 < n_layer) fill(bpf_c[il], {&L[il + 1].hc_adi, &L[il + 1].hc_aup}, CAP);
        else fill(bpf_c[il], {&out_hc_down, &out_hc_up, &output}, CAP);
    }
    if (cfg.verbose)
        fprintf(stderr, "[whizzfer] look-ahead L2 prefetch (copy engine, %d MB, points %d):%s%s\n", g_bpf_mb, g_bpf_sel,
                g_bpf ? " plain steps" : "", g_bpf_v ? " verify passes" : "");
}

void Engine::Impl::alloc_spec() {
    if (cfg.spec_k < 1 || cfg.spec_k > NTV - 1) throw std::runtime_error("spec_k must be 1.." + std::to_string(NTV - 1));
    CK(cudaSetDevice(cfg.dev0));
    auto f = [](size_t n) { return (float*)dmalloc(n * 4); };
    auto q8 = [](size_t K) { Q8 q; q.q = (int8_t*)dmalloc(K); q.d = (float*)dmalloc(K / 32 * 4); q.s = (float*)dmalloc(K / 32 * 4); return q; };
    const size_t C = (size_t)cfg.max_ctx + 8;  // positions max_ctx.. are scratch slots for rejected rows
    kc_m = dmalloc(C * 512 * (cfg.kv8 ? 1 : 2)); vc_m = dmalloc(C * 512 * (cfg.kv8 ? 1 : 2));
    if (cfg.kv8) { kcs_m = (__half*)dmalloc(C * 16 * 2); vcs_m = (__half*)dmalloc(C * 16 * 2); }
    raw_m = (__half*)dmalloc((size_t)IDX_RAW_RING * 128 * 2);
    pool_m = dmalloc((C / 4 + 1) * 128 * (cfg.pool16 ? 2 : 4));
    mtp_h = f(HCD); mtp_hprev = f(HCD); res_m = f(HCD);
    mq4.q = (int8_t*)dmalloc(4 * 4096); mq4.d = f(4 * 128); mq4.s = f(4 * 128);
    mq_v.q = (int8_t*)dmalloc((size_t)4 * NTV * 4096); mq_v.d = f(4 * NTV * 128); mq_v.s = f(4 * NTV * 128);
    res_mv = f((size_t)NTV * HCD);
    mkb.part = f((size_t)NTV * 8 * 260); mkb.rstd = f(NTV * 4); mkb.lo = f(NTV * 260); mkb.mixed = f((size_t)NTV * NE);
    mkb.qkv = f((size_t)NTV * 9216); mkb.ki = f(NTV * 128); mkb.mq = q8((size_t)NTV * NE); pos_k = (int*)dmalloc(64);
    CK(cudaStreamCreateWithFlags(&smk, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&ev_mk, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ev_mkj, cudaEventDisableTiming));
    cpos = (int*)dmalloc(64); dpos = (int*)dmalloc(64); drafts_dev = (int*)dmalloc(64); io_dev = (int*)dmalloc(IO_INTS * 4);
    tok_dev = (int*)dmalloc(64); best_m = (unsigned long long*)dmalloc(16);
    conf_part = f(SUMEXP_BLOCKS); conf_par = f(4);
    {
        const float par[4] = {cfg.spec_p_draft, 0.f, 0.f, 0.f};
        CK(cudaMemcpy(conf_par, par, sizeof par, cudaMemcpyHostToDevice));
    }
    CK(cudaStreamCreateWithFlags(&sb, cudaStreamNonBlocking));
    const size_t N = NTV, ld = (size_t)cfg.max_ctx / 4 + 1;
    in_dev_v = f(N * 2 * NE); res_v = f(N * HCD); mixed_v = f(N * NE); part_v = f(N * 8 * 260); rstd_v = f(N * 4);
    lo_fv = f(N * 260); qkvz_v = f((size_t)std::max(1, n_gdn) * N * 12352); kvs_v = f((size_t)std::max(1, n_gdn) * N * KVS);
    o_v = f(N * 4096); qkv_v = f(N * 9216); qatt_v = f(N * 4096); qi_raw_v = f(N * 512); ki_raw_v = f(N * 128); qi_v = f(N * 512);
    scores_v = f(N * ld); pm_v = f(N * 16 * ATT_NSPLIT); pl_v = f(N * 16 * ATT_NSPLIT); po_v = f(N * 16 * ATT_NSPLIT * 256);
    rlog_v = f(N * 260); ext_v = f(N * NE); pkey_v = f(N * HCD); pval_v = f(N * NE); pst_v = f(N * 8);
    logits_v = f(N * (size_t)n_vocab);
    sel_v = (int*)dmalloc(N * QSA_SEL * 4); nsel_v = (int*)dmalloc(N * 4); toks_v = (int*)dmalloc(64);
    ticket_v = (unsigned int*)dmalloc(N * 4); route_v = (MoeRoute*)dmalloc(N * sizeof(MoeRoute));
    best_v = (unsigned long long*)dmalloc(N * 8);
    mixed_qv = q8(N * NE); o_qv = q8(N * 4096); att_qv = q8(N * 4096); h_qv = q8(N * 9 * FFE);
    if (has_dev1 && n_remote > 0) {
        CK(cudaSetDevice(cfg.dev1));
        x1v = q8(N * NE); h1v = q8(N * 9 * FFE); route1v = (MoeRoute*)dmalloc(N * sizeof(MoeRoute)); part1v = f(N * NE);
    }
    CK(cudaSetDevice(cfg.dev0));
    CK(cudaHostAlloc(&in_host_v, N * 2 * NE * 4, cudaHostAllocPortable));
    CK(cudaHostAlloc(&toks_host, 64, cudaHostAllocPortable));
    CK(cudaHostAlloc(&io_host, IO_INTS * 4, cudaHostAllocPortable));
    CK(cudaHostAlloc(&tokin_host, 64, cudaHostAllocPortable));
    memset(toks_host, 0, 64); memset(io_host, 0, IO_INTS * 4); memset(tokin_host, 0, 64);
    if (n_remote) {
        CK(cudaHostAlloc(&slots_v, sizeof(XchSlotV) * n_remote, cudaHostAllocPortable | cudaHostAllocMapped));
        memset(slots_v, 0, sizeof(XchSlotV) * n_remote);
    }
    // the MTP embeds tokens it drafted itself: map the token embedding (held in RAM) for the device
    if (tok_data == tok_embd->data) throw std::runtime_error("MTP needs the token embedding in RAM");
    CK(cudaHostRegister((void*)tok_data, tok_embd->nbytes(), cudaHostRegisterMapped | cudaHostRegisterPortable));
    void* dp = nullptr;
    CK(cudaHostGetDevicePointer(&dp, (void*)tok_data, 0));
    tok_map = (const uint8_t*)dp;
    if (has_dev1 && n_remote > 0) { CK(cudaSetDevice(cfg.dev1)); CK(cudaDeviceSynchronize()); }
    CK(cudaSetDevice(cfg.dev0)); CK(cudaDeviceSynchronize());
}

// PLE key/value projections (BF16) of NT tokens; x rows 2 * NE apart
template <int NT>
static void ple_gemv_nt(cudaStream_t st, const void* wk, const void* wv, const float* x, float* pkey, float* pval) {
    k_gemv_bf16_v<NT, 2><<<HCD / 16, 256, 0, st>>>(wk, HCD, NE, x, 2 * NE, pkey);
    k_gemv_bf16_v<NT, 2><<<NE / 16, 256, 0, st>>>(wv, NE, NE, x, 2 * NE, pval);
}
static void ple_gemv_v(cudaStream_t st, int NT, const void* wk, const void* wv, const float* x, float* pkey, float* pval) {
    static_assert(NTV == 8, "ple_gemv_v dispatches 1..8 tokens");
    switch (NT) {
        case 1: ple_gemv_nt<1>(st, wk, wv, x, pkey, pval); break;
        case 2: ple_gemv_nt<2>(st, wk, wv, x, pkey, pval); break;
        case 3: ple_gemv_nt<3>(st, wk, wv, x, pkey, pval); break;
        case 4: ple_gemv_nt<4>(st, wk, wv, x, pkey, pval); break;
        case 5: ple_gemv_nt<5>(st, wk, wv, x, pkey, pval); break;
        case 6: ple_gemv_nt<6>(st, wk, wv, x, pkey, pval); break;
        case 7: ple_gemv_nt<7>(st, wk, wv, x, pkey, pval); break;
        default: ple_gemv_nt<8>(st, wk, wv, x, pkey, pval); break;
    }
}

template <int TD, int TU>
static void hc_mix_v(cudaStream_t st, const DT& norm, const DT& down, const DT& up, const float* res, float eps, float* part,
                     float* rstd, float* lo_f, float* mixed, const Q8& mixed_q, int NT) {
    hc_mix_n<TD, TU>(st, norm, down, up, res, eps, part, rstd, lo_f, mixed, mixed_q, NT);
}

// one MTP row that only writes its cache entries (K/V and the indexer key) at *pos_p: (h of the previous position, token)
void Engine::Impl::mtp_kv_row(const int* tok_p, const float* h, const int* pos_p) {
    Layer& y = M;
    k_mtp_prep<<<4, 256, 0, s0>>>(tok_map, (int)tok_embd->row_bytes(), tok_p, h, m_enorm.f(), m_hnorm.f(), eps, mq4);
    gemvq_v<4096, T_Q5_K>(s0, seg1(m_eh), 4, Q8{mq4.q, mq4.d, mq4.s}, OutStoreV{res_m, NE, 1.f});
    hc_mix<T_Q5_K, T_Q5_K>(s0, y.hc_an, y.hc_adi, y.hc_aup, res_m, eps, part, rstd, lo_f, mixed, mixed_q);
    Segs sg; sg.n = 2;
    sg.s[0] = {y.wk.d, (int)y.wk.ne[1], y.wk.row_bytes, 8192};
    sg.s[1] = {y.wv.d, (int)y.wv.ne[1], y.wv.row_bytes, 8704};
    gemvq<NE, T_Q5_K>(s0, sg, mixed_q, OutStore{qkv, 1.f});
    l_qk_prep(18, qkv, y, qatt, kv_mtp(), pos_p);
    k_gemv_bf16_gated<<<128 / 8, 256, 0, s0>>>((const __nv_bfloat16*)y.ik.d, 128, NE, mixed, ki_raw, pos_p, -1);
    l_idx_prep(5, qi_raw, ki_raw, y, pos_p, raw_m, pool_m, qi);
}

// the MTP cache entries of R rows in one batch (k_mtp_prep_v; the same values as R mtp_kv_row calls). g_mtpkvb 1:
// mtp_prep_v before k_accept (it reads mtp_hprev), mtp_kv_v after it on s0 with the verify buffers (free once the LM
// head ran): row 0 at toks[8] (cpos[0]), row r at cpos[r]. g_mtpkvb 2: both on smk with mkb, positions from pos_out.
void Engine::Impl::mtp_prep_v(int R, cudaStream_t st, const int* toks, const float* res, const int* pos0_p,
                              const int* pos_p, int* pos_out) {
    k_mtp_prep_v<<<dim3(4, R), 256, 0, st>>>(tok_map, (int)tok_embd->row_bytes(), toks, mtp_hprev, res, m_enorm.f(),
                                             m_hnorm.f(), eps, mq_v, pos0_p, pos_p, pos_out);
}
void Engine::Impl::mtp_kv_v(int R, cudaStream_t st, const MkBuf& b, const int* pos_arr) {
    Layer& y = M;
    for (int r0 = 0; r0 < 4 * R; r0 += NTV) {
        const int n = std::min(NTV, 4 * R - r0);
        gemvq_v<4096, T_Q5_K>(st, seg1(m_eh), n, Q8{mq_v.q + (size_t)r0 * 4096, mq_v.d + (size_t)r0 * 128, mq_v.s + (size_t)r0 * 128},
                              OutStoreV{res_mv + (size_t)r0 * NE, NE, 1.f});
    }
    hc_mix_n<T_Q5_K, T_Q5_K>(st, y.hc_an, y.hc_adi, y.hc_aup, res_mv, eps, b.part, b.rstd, b.lo, b.mixed, b.mq, R);
    Segs sg; sg.n = 2;
    sg.s[0] = {y.wk.d, (int)y.wk.ne[1], y.wk.row_bytes, 8192};
    sg.s[1] = {y.wv.d, (int)y.wv.ne[1], y.wv.row_bytes, 8704};
    gemvq_v<NE, T_Q5_K>(st, sg, R, b.mq, OutStoreV{b.qkv, 9216, 1.f});
    k_gemv_bf16_gated<<<dim3(128 / 8, R), 256, 0, st>>>((const __nv_bfloat16*)y.ik.d, 128, NE, b.mixed, b.ki, pos_arr, -1);
    if (cfg.kv8)
        k_mtp_put_v<int8_t><<<dim3(2, R), 256, 0, st>>>(b.qkv, y.kn.f(), (int8_t*)kc_m, (int8_t*)vc_m, kcs_m, vcs_m,
                                                        b.ki, raw_m, pos_arr, eps, rope_base, n_rot, cfg.max_ctx);
    else
        k_mtp_put_v<__half><<<dim3(2, R), 256, 0, st>>>(b.qkv, y.kn.f(), (__half*)kc_m, (__half*)vc_m, nullptr, nullptr,
                                                        b.ki, raw_m, pos_arr, eps, rope_base, n_rot, cfg.max_ctx);
    if (cfg.pool16) k_idx_pool_vp<__half><<<R, 128, 0, st>>>(b.ki, y.ikn.f(), rope_base, n_rot, pos_arr, raw_m, (__half*)pool_m, cfg.max_ctx);
    else k_idx_pool_vp<float><<<R, 128, 0, st>>>(b.ki, y.ikn.f(), rope_base, n_rot, pos_arr, raw_m, (float*)pool_m, cfg.max_ctx);
}

// draft row j: token (bonus token for j = 0, else draft j-1) at dpos[j] with h = mtp_h; drafts the next token
void Engine::Impl::mtp_draft_row(int j, int parts) {
    Layer& y = M;
    const int* tok_p = j == 0 ? io_dev + 1 : drafts_dev + (j - 1);
    const int* pos_p = dpos + j;
    if (parts & 1) {
        k_mtp_prep<<<4, 256, 0, s0>>>(tok_map, (int)tok_embd->row_bytes(), tok_p, mtp_h, m_enorm.f(), m_hnorm.f(), eps, mq4);
        gemvq_v<4096, T_Q5_K>(s0, seg1(m_eh), 4, Q8{mq4.q, mq4.d, mq4.s}, OutStoreV{res_m, NE, 1.f});
        hc_mix<T_Q5_K, T_Q5_K>(s0, y.hc_an, y.hc_adi, y.hc_aup, res_m, eps, part, rstd, lo_f, mixed, mixed_q);
        Segs sg; sg.n = 3;
        sg.s[0] = {y.wq.d, (int)y.wq.ne[1], y.wq.row_bytes, 0};
        sg.s[1] = {y.wk.d, (int)y.wk.ne[1], y.wk.row_bytes, 8192};
        sg.s[2] = {y.wv.d, (int)y.wv.ne[1], y.wv.row_bytes, 8704};
        gemvq<NE, T_Q5_K>(s0, sg, mixed_q, OutStore{qkv, 1.f});
        l_qk_prep(18, qkv, y, qatt, kv_mtp(), pos_p);
        k_gemv_bf16_gated<<<512 / 8, 256, 0, s0>>>((const __nv_bfloat16*)y.iq.d, 512, NE, mixed, qi_raw, pos_p, QSA_TOPB);
        k_gemv_bf16_gated<<<128 / 8, 256, 0, s0>>>((const __nv_bfloat16*)y.ik.d, 128, NE, mixed, ki_raw, pos_p, -1);
        l_idx_prep(5, qi_raw, ki_raw, y, pos_p, raw_m, pool_m, qi);
        l_qsa_score((cfg.max_ctx / 4 + 127) / 128, qi, pool_m, pos_p, qsa_scores);
        k_qsa_topk<<<1, 1024, 0, s0>>>(qsa_scores, pos_p, qsa_sel, qsa_nsel, qsa_on ? QSA_TOPB : 1 << 30);
        l_attn_sel(dim3(2, ATT_NSPLIT), qatt, kv_mtp(), pos_p, qsa_sel, qsa_nsel, pm, pl, po);
        k_attn_combine2<<<16, 256, 0, s0>>>(pm, pl, po, qkv, att_q);
        gemvq<4096, T_Q5_K>(s0, seg1(y.wo), att_q, OutCombine{res_m, lo_f + 256});
        hc_mix<T_Q5_K, T_Q5_K>(s0, y.hc_fn, y.hc_fdi, y.hc_fup, res_m, eps, part, rstd, lo_f, mixed, mixed_q);
        router_dec((NEXP + 1 + 3) / 4, s0, y.router, y.sg, mixed, rlog, ticket, route);
        k_moe_gateup2<T_Q5_K, T_Q5_K><<<dim3(16, NUSED + 1), 256, 0, s0>>>(y.gate_e.d, y.up_e.d, y.gate_e.row_bytes,
            y.gate_e.estride, y.gate_s.d, y.up_s.d, y.gate_s.row_bytes, route, NUSED, mixed_q, h_q);
        k_moe_down2<T_Q5_K, T_Q5_K><<<NE / 8, 256, 0, s0>>>(y.down_e.d, y.down_e.row_bytes, y.down_e.estride, y.down_s.d,
            y.down_s.row_bytes, route, NUSED, h_q, 3, nullptr, res_m, lo_f + 256, nullptr);
        hc_mix<T_Q5_K, T_Q5_K>(s0, m_hhn, m_hhd, m_hhu, res_m, eps, part, rstd, lo_f, mixed, mixed_q);
    }
    if (!(parts & 2)) return;
    Segs so; so.n = 1;
    if (dsk_bits) {  // coarse logits for every draft row, exact ones near the top
        CK(cudaMemsetAsync(dsk_max, 0, 4, s0));
        k_sketch_coarse<<<dsk_grid * 4, 256, 0, s0>>>((const uint2*)dsk_bits, dsk_scale, draft_vocab, mixed_q, dsk_coarse, dsk_max,
                                                      dsk_map);
        k_sketch_fix<NE, T_Q6_K><<<dsk_grid * 2, 256, 0, s0>>>(output.d, output.row_bytes, dmap, draft_vocab, mixed_q,
                                                             dsk_coarse, logits, dsk_max, g_dsk_delta, 1.f, 0.f);
    } else if (dhead.d) {
        so.s[0] = {dhead.d, draft_vocab, dhead.row_bytes, 0};
        gemvq<NE, 2>(s0, so, mixed_q, OutStore{logits, 1.f});
    } else if (dmap) {  // the listed rows of the LM head
        k_gemvq_map<NE, T_Q6_K><<<(draft_vocab + 15) / 16, 256, 0, s0>>>(output.d, output.row_bytes, dmap, draft_vocab,
                                                                        mixed_q, OutStore{logits, 1.f});
    } else {
        so.s[0] = {output.d, draft_vocab, output.row_bytes, 0};
        gemvq<NE, T_Q6_K>(s0, so, mixed_q, OutStore{logits, 1.f});
    }
    CK(cudaMemsetAsync(best_m, 0, 8, s0));
    k_argmax<<<128, 256, 0, s0>>>(logits, draft_vocab, best_m);
    if (samp_on) sample_rows(logits, draft_vocab, best_m, 1, dpos + j, 1, 0, samp_conf + j, dmap);  // same noise as the model's
    k_draft_store<<<1, 256, 0, s0>>>(best_m, j, drafts_dev, io_dev, res_m, mtp_h, dmap);
}

void Engine::Impl::layer_moe_v(int il, int NT) {
    Layer& y = L[il];
    if (!skp(SK_ROUTER)) router_dec(dim3((NEXP + 1 + 3) / 4, NT), s0, y.router, y.sg, mixed_v, rlog_v, ticket_v, route_v);
    route_tab(route_v, NT, il);
    if (prof) mark(vlab(NT, "router"));
    struct MarkAtEnd {  // the MoE part, labelled by where its experts are
        Impl* p; int NT; bool remote;
        ~MarkAtEnd() { if (p->prof) p->mark(p->vlab(NT, remote ? "moe_remote" : "moe_local")); }
    } mae{this, NT, y.moe_dev != 0};
    if (rstat_on) k_route_count<<<1, 32, 0, s0>>>(route_v, NT, rstat + il * NEXP);
    if (y.moe_dev == 0 && skp(SK_MOE)) return;
    if (y.moe_dev != 0 && skp(SK_REMOTE)) {  // ablation: the shared expert only (no send, wait or second-card experts)
        k_moe_gateup2<T_IQ4_XS, T_Q8R_ID><<<dim3(16, 1, NT), 256, 0, s0>>>(nullptr, nullptr, 0, 0, y.gate_s.d, y.up_s.d,
            y.gate_s.row_bytes, route_v, 0, mixed_qv, h_qv);
        k_moe_down2<T_Q4_K, T_Q8R_ID><<<dim3(NE / 8, NT), 256, 0, s0>>>(nullptr, 0, 0, y.down_s.d, y.down_s.row_bytes,
            route_v, 0, h_qv, 2, nullptr, res_v, lo_fv + 256, nullptr);
        return;
    }
    if (g_dd0 && cfg.moe_dedup == 3 && y.moe_dev == 0) {  // dedup gate/up and down on the 5070 Ti (as --dedup)
        gu_d(s0, y, false, route_v, NT, 3, nullptr, 0, mixed_qv, h_qv);
        dn_d(s0, y, false, route_v, NT, 3, nullptr, 0, h_qv, nullptr, res_v, lo_fv + 256, nullptr);
        return;
    }
    if (cfg.moe_dedup == 2 && y.moe_dev == 0) {  // dedup gate/up, then the per-token down kernel
        gu_d(s0, y, false, route_v, NT, 3, nullptr, 0, mixed_qv, h_qv);
        k_moe_down2<T_Q4_K, T_Q8R_ID><<<dim3(NE / 8, NT), 256, 0, s0>>>(y.down_e.d, y.down_e.row_bytes, y.down_e.estride,
            y.down_s.d, y.down_s.row_bytes, route_v, NUSED, h_qv, 3, nullptr, res_v, lo_fv + 256, nullptr);
        return;
    }
    if (cfg.moe_dedup == 1) {
        if (y.moe_dev == 0) {
            gu_d(s0, y, false, route_v, NT, 3, nullptr, 0, mixed_qv, h_qv);
            dn_d(s0, y, false, route_v, NT, 3, nullptr, 0, h_qv, nullptr, res_v, lo_fv + 256, nullptr);
            return;
        }
        const bool hot = y.n_hot > 0;
        XchSlotV* slot = slots_v + slot_of[il];
        k_xsend_v<<<1, 256, 0, s0>>>(mixed_qv, route_v, slot, step_dev0, il, NT);
        gu_d(s0, y, true, route_v, NT, hot ? 3 : 2, y.hmap0, 1, mixed_qv, h_qv);
        l2_touch(il, true);
        k_xwait_v<<<1, 256, 0, s0>>>(slot, step_dev0, il, ext_v, xerr, NT);
        dn_d(s0, y, true, route_v, NT, (hot ? 3 : 2) | 4, y.hmap0, 1, h_qv, ext_v, res_v, lo_fv + 256, nullptr);
        return;
    }
    if (y.moe_dev == 0) {
        k_moe_gateup2<T_IQ4_XS, T_Q8R_ID><<<dim3(16, NUSED + 1, NT), 256, 0, s0>>>(y.gate_e.d, y.up_e.d, y.gate_e.row_bytes,
            y.gate_e.estride, y.gate_s.d, y.up_s.d, y.gate_s.row_bytes, route_v, NUSED, mixed_qv, h_qv);
        k_moe_down2<T_Q4_K, T_Q8R_ID><<<dim3(NE / 8, NT), 256, 0, s0>>>(y.down_e.d, y.down_e.row_bytes, y.down_e.estride,
            y.down_s.d, y.down_s.row_bytes, route_v, NUSED, h_qv, 3, nullptr, res_v, lo_fv + 256, nullptr);
        return;
    }
    XchSlotV* slot = slots_v + slot_of[il];
    k_xsend_v<<<1, 256, 0, s0>>>(mixed_qv, route_v, slot, step_dev0, il, NT);
    k_moe_gateup2<T_IQ4_XS, T_Q8R_ID><<<dim3(16, 1, NT), 256, 0, s0>>>(nullptr, nullptr, 0, 0, y.gate_s.d, y.up_s.d,
        y.gate_s.row_bytes, route_v, 0, mixed_qv, h_qv);
    if (g_xwf & 1) {  // the shared expert's down sums before the wait (into ext_v), the reply added by k_xwait_add
        k_moe_down2<T_Q4_K, T_Q8R_ID><<<dim3(NE / 8, NT), 256, 0, s0>>>(nullptr, 0, 0, y.down_s.d, y.down_s.row_bytes,
            route_v, 0, h_qv, 2, nullptr, nullptr, nullptr, ext_v);
        l2_touch(il, true);
        k_xwait_add<<<NE / 256, 256, 0, s0>>>(&slot->seq_out, slot->out, step_dev0, il, ext_v, res_v, lo_fv + 256, xerr,
                                              NT);
        return;
    }
    l2_touch(il, true);
    k_xwait_v<<<1, 256, 0, s0>>>(slot, step_dev0, il, ext_v, xerr, NT);
    k_moe_down2<T_Q4_K, T_Q8R_ID><<<dim3(NE / 8, NT), 256, 0, s0>>>(nullptr, 0, 0, y.down_s.d, y.down_s.row_bytes, route_v, 0,
        h_qv, 2 | 4, ext_v, res_v, lo_fv + 256, nullptr);
}

void Engine::Impl::enqueue_v_dev1(int NT) {
    CK(cudaSetDevice(cfg.dev1));
    CK(cudaMemcpyAsync(step_dev1, step_host, 4, cudaMemcpyHostToDevice, s1));
    for (int il = 0; il < n_layer; ++il) {
        if (slot_of[il] < 0) continue;
        if (skp(SK_REMOTE)) break;
        Layer& y = L[il];
        XchSlotV* slot = slots_v + slot_of[il];
        k_xrecv_v<<<1, 256, 0, s1>>>(slot, step_dev1, il, x1v, route1v, xerr, NT);
        if (cfg.moe_dedup == 2 || cfg.moe_dedup == 3) {  // dedup gate/up (bit-identical), per-token down
            gu_d(s1, y, false, route1v, NT, 1, nullptr, 0, x1v, h1v);
            if (g_dn1)  // dedup down: each expert's rows once for all its tokens (as --dedup)
                dn_d(s1, y, false, route1v, NT, 1, nullptr, 0, h1v, nullptr, nullptr, nullptr, part1v);
            else
                k_moe_down2<T_Q4_K, T_Q8R_ID><<<dim3(NE / 8, NT), 256, 0, s1>>>(y.down_e.d, y.down_e.row_bytes,
                    y.down_e.estride, nullptr, 0, route1v, NUSED, h1v, 1, nullptr, nullptr, nullptr, part1v);
            k_xreply_v<<<1, 256, 0, s1>>>(part1v, slot, step_dev1, il, NT, route1v);
            continue;
        }
        if (cfg.moe_dedup == 1) {
            const int side = y.n_hot > 0 ? 2 : 0;
            gu_d(s1, y, false, route1v, NT, 1, y.hmap1, side, x1v, h1v);
            dn_d(s1, y, false, route1v, NT, 1, y.hmap1, side, h1v, nullptr, nullptr, nullptr, part1v);
            k_xreply_v<<<1, 256, 0, s1>>>(part1v, slot, step_dev1, il, NT, route1v);
            continue;
        }
        k_moe_gateup2<T_IQ4_XS, T_Q8R_ID><<<dim3(16, NUSED, NT), 256, 0, s1>>>(y.gate_e.d, y.up_e.d, y.gate_e.row_bytes,
            y.gate_e.estride, nullptr, nullptr, 0, route1v, NUSED, x1v, h1v);
        k_moe_down2<T_Q4_K, T_Q8R_ID><<<dim3(NE / 8, NT), 256, 0, s1>>>(y.down_e.d, y.down_e.row_bytes, y.down_e.estride,
            nullptr, 0, route1v, NUSED, h1v, 1, nullptr, nullptr, nullptr, part1v);
        k_xreply_v<<<1, 256, 0, s1>>>(part1v, slot, step_dev1, il, NT, route1v);
    }
    if (lms_ok() && !skp(SK_LM_HEAD)) {
        const int n1 = n_vocab - lms_r0;
        k_xrecv_v<<<1, 256, 0, s1>>>(lms_slot, step_dev1, LMS_IL, lms_x, lms_route, xerr, NT);
        gemvq_v<NE, T_Q6_K>(s1, lms_seg1(), NT, lms_x, OutStoreV{lms_lg, n1, 1.f});
        k_lms_topk<<<NT, 1024, 0, s1>>>(lms_lg, n1, n1, lms_r0, lms_slot, step_dev1, LMS_IL, NT, lms_cnt);
    }
    CK(cudaSetDevice(cfg.dev0));
}

// verify pass over NT tokens at positions pos..pos+NT-1, then acceptance, state commit, MTP catch-up and drafts
void Engine::Impl::enqueue_v(int NT) {
    CK(cudaMemcpyAsync(in_dev_v, in_host_v, (size_t)NT * 2 * NE * 4, cudaMemcpyHostToDevice, s0));
    CK(cudaMemcpyAsync(pos_dev, pos_host, 4, cudaMemcpyHostToDevice, s0));
    CK(cudaMemcpyAsync(step_dev0, step_host, 4, cudaMemcpyHostToDevice, s0));
    CK(cudaMemcpyAsync(toks_v, toks_host, 64, cudaMemcpyHostToDevice, s0));
    // the MTP entry of the first position when it is missing (toks[8]: its position, or a scratch slot)
    auto vm = [&](const char* l) { if (prof) mark(vlab(NT, l)); };
    vm("start");
    bpf_nb = g_bpf_blocks_v;
    if (!skp(SK_MTPKV) && g_mtpkvb == 0) mtp_kv_row(toks_v, mtp_hprev, toks_v + 8);
    vm("mtp_kv");
    k_embed<<<dim3(NE / 256, NT), 256, 0, s0>>>(in_dev_v, res_v);
    vm("embed");
    if (g_bpf_v) bpf(bpf_a, 0);
    const int ld = cfg.max_ctx / 4 + 1;
    for (int il = 0; il < n_layer; ++il) {
        Layer& y = L[il];
        const bool T_ = dump && (il == dbg_layer || dbg_layer == 1000);  // same taps as the step path (token 0)
        if (T_) tap_v("res_in", res_v, HCD);
        if (il == ple_layer && !skp(SK_PLE)) {
            if (T_) tap_v("ple_emb", in_dev_v + NE, NE);
            ple_gemv_v(s0, NT, y.ple_key.d, y.ple_val.d, in_dev_v + NE, pkey_v, pval_v);
            k_ple_stats<<<NT, 256, 0, s0>>>(pkey_v, pval_v, res_v, y.ple_nk.f(), y.ple_nq.f(), eps, pst_v);
            k_ple_apply_v<<<HCD / 256, 256, 0, s0>>>(pval_v, pst_v, y.ple_nc.f(), y.ple_conv.f(), ple_ring, res_v, pos_dev, eps, NT);
            if (T_) tap_v("res_after_ple", res_v, HCD);
            vm("ple");
        }
        if (!skp(SK_HC)) hc_mix_v<T_Q8R_ID, T_Q6_K>(s0, y.hc_an, y.hc_adi, y.hc_aup, res_v, eps, part_v, rstd_v, lo_fv, mixed_v, mixed_qv, NT);
        vm("hc_mix");
        if (T_) { tap_v("attn_lo", lo_fv, 260); tap_v("attn_mixed", mixed_v, NE); }
        if (y.recur) {
            Segs sg; sg.n = 2;
            sg.s[0] = {y.qkvz.d, (int)y.qkvz.ne[1], y.qkvz.row_bytes, 0};
            sg.s[1] = {y.ba.d, (int)y.ba.ne[1], y.ba.row_bytes, 12288};
            float* qz = qkvz_v + (size_t)y.gdn_idx * NTV * 12352;
            if (!skp(SK_GDN_IN)) gemvq_v<NE, T_Q5_K, T_Q8R_ID>(s0, sg, NT, mixed_qv, OutStoreV{qz, 12352, 1.f});
            vm("gdn_in");
            if (g_bpf_v) bpf(bpf_b, il);
            if (T_) tap_v("qkvz", qz, 12288 + 64);
            float* S = gdn_S + (size_t)y.gdn_idx * 32 * 128 * 128;
            float* ring = gdn_ring + (size_t)y.gdn_idx * 4 * 8192;
            if (!skp(SK_GDN_CORE)) {
            const bool gpf = (g_gdnpf & 1) && g_gdnv3 && g_gdnv2;  // k_gdn_post inside k_gdn_v3
            if (g_gdnv3 && g_gdnv2)
                k_gdn_v3<<<32, 128, 0, s0>>>(qz, y.conv.f(), ring, y.dt.f(), y.a.f(), S, o_v,
                                             kvs_v + (size_t)y.gdn_idx * NTV * KVS, pos_dev, NT, eps,
                                             gdncd_on() ? gdn_pend : nullptr, qz + 8192, y.ssm_norm.f(),
                                             gpf ? o_qv : Q8{});
            else
            (g_gdnv2 ? k_gdn_v2 : k_gdn_v)<<<dim3(32, 4), 128, 0, s0>>>(qz, y.conv.f(), ring, y.dt.f(), y.a.f(), S, o_v,
                                                  kvs_v + (size_t)y.gdn_idx * NTV * KVS, pos_dev, NT, eps);
            if (!gpf) k_gdn_post<<<dim3(32, NT), 128, 0, s0>>>(o_v, qz + 8192, y.ssm_norm.f(), eps, o_qv, 12352);
            }
            vm("gdn_core");
            if (T_) tap_v("gdn_o", o_v, 4096);
            if (!skp(SK_GDN_OUT)) gemvq_v<4096, T_Q8R_ID>(s0, seg1(y.ssm_out), NT, o_qv, OutCombineV{res_v, lo_fv + 256});
            vm("gdn_out");
        } else {
            Segs sg; sg.n = 3;
            sg.s[0] = {y.wq.d, (int)y.wq.ne[1], y.wq.row_bytes, 0};
            sg.s[1] = {y.wk.d, (int)y.wk.ne[1], y.wk.row_bytes, 8192};
            sg.s[2] = {y.wv.d, (int)y.wv.ne[1], y.wv.row_bytes, 8704};
            if (!skp(SK_ATTN_IN)) gemvq_v<NE, T_Q8R_ID>(s0, sg, NT, mixed_qv, OutStoreV{qkv_v, 9216, 1.f});
            vm("attn_in");
            if (g_bpf_v) bpf(bpf_b, il);
            if (T_) tap_v("qkv", qkv_v, 9216);
            const KvL kvl = kv_at(y.attn_idx);
            if (!skp(SK_ATTN_CORE)) {
            l_qk_prep(dim3(18, NT), qkv_v, y, qatt_v, kvl, pos_dev);
            __half* rawl = idx_raw + (size_t)y.attn_idx * cfg.max_ctx * 128;
            void* pooll = pool_at(y.attn_idx);
            k_gemv_bf16_gated<<<dim3(512 / 8, NT), 256, 0, s0>>>((const __nv_bfloat16*)y.iq.d, 512, NE, mixed_v, qi_raw_v, pos_dev, QSA_TOPB);
            k_gemv_bf16_gated<<<dim3(128 / 8, NT), 256, 0, s0>>>((const __nv_bfloat16*)y.ik.d, 128, NE, mixed_v, ki_raw_v, pos_dev, -1);
            l_idx_prep(dim3(5, NT), qi_raw_v, ki_raw_v, y, pos_dev, rawl, pooll, qi_v, false);
            l_idx_pool_v(NT, ki_raw_v, y, pos_dev, rawl, pooll);
            l_qsa_score(dim3((cfg.max_ctx / 4 + 127) / 128, NT), qi_v, pooll, pos_dev, scores_v, ld);
            k_qsa_topk<<<NT, 1024, 0, s0>>>(scores_v, pos_dev, sel_v, nsel_v, qsa_on ? QSA_TOPB : 1 << 30, ld);
            vm("attn_index");
            const int nv = (pos + 1) / 4;  // token 0
            if (T_ && nv > QSA_TOPB) {
                if (!cfg.pool16) tap_v("pool_last", (float*)pooll + (size_t)(nv - 1) * 128, 128);
                tap_v("qi", qi_v, 512);
                tap_v("scores", scores_v, nv);
                tap_v("nsel", nsel_v, 1, true);
                tap_v("sel", sel_v, QSA_SEL, true);
            }
            l_attn_sel(dim3(2, ATT_NSPLIT, NT), qatt_v, kvl, pos_dev, sel_v, nsel_v, pm_v, pl_v, po_v);
            k_attn_combine2<<<dim3(16, NT), 256, 0, s0>>>(pm_v, pl_v, po_v, qkv_v, att_qv);
            }  // !skp(SK_ATTN_CORE)
            vm("attn_core");
            if (!skp(SK_ATTN_OUT)) gemvq_v<4096, T_Q8R_ID>(s0, seg1(y.wo), NT, att_qv, OutCombineV{res_v, lo_fv + 256});
            vm("attn_out");
        }
        if (T_) tap_v("res_mid", res_v, HCD);
        if (!skp(SK_HC)) hc_mix_v<T_Q8R_ID, T_Q6_K>(s0, y.hc_fn, y.hc_fdi, y.hc_fup, res_v, eps, part_v, rstd_v, lo_fv, mixed_v, mixed_qv, NT);
        vm("hc_mix");
        if (T_) { tap_v("ffn_lo", lo_fv, 260); tap_v("ffn_mixed", mixed_v, NE); }
        if (g_bpf_v) bpf(bpf_c, il);
        layer_moe_v(il, NT);
        if (g_bpf_v) bpf(bpf_a, il + 1);
        if (T_) { tap_v("route", route_v, sizeof(MoeRoute) / 4); tap_v("res_out", res_v, HCD); }
    }
    if (!skp(SK_MTPKV) && g_mtpkvb == 2) {  // the pass's MTP rows beside the head mix and the LM head
        mk_fork();
        mtp_prep_v(NT, smk, toks_v, res_v, toks_v + 8, pos_dev, pos_k);
        mtp_kv_v(NT, smk, mkb, pos_k);
        mk_end();
    }
    if (!skp(SK_HEAD)) hc_mix_v<T_Q8R_ID, T_Q8R_ID>(s0, out_hc_norm, out_hc_down, out_hc_up, res_v, eps, part_v, rstd_v, lo_fv, mixed_v, mixed_qv, NT);
    vm("head_mix");
    const bool lsk = lsk_ok() && !lms_ok() && !skp(SK_LM_HEAD);
    if (!skp(SK_LM_HEAD)) {
        if (lms_ok()) {
            k_xsend_v<<<1, 256, 0, s0>>>(mixed_qv, route_v, lms_slot, step_dev0, LMS_IL, NT);
            gemvq_v<NE, T_Q6_K>(s0, lms_seg0(), NT, mixed_qv, OutStoreV{logits_v, n_vocab, 1.f});
            k_lms_merge<<<dim3((n_vocab - lms_r0 + 4095) / 4096, NT), 256, 0, s0>>>(lms_slot, step_dev0, LMS_IL, logits_v,
                                                                                    n_vocab, lms_r0, n_vocab, xerr);
        } else if (lsk) lsk_coarse(NT, mixed_qv, logits_v);
        else gemvq_v<NE, T_Q6_K>(s0, seg1(output), NT, mixed_qv, OutStoreV{logits_v, n_vocab, 1.f});
    }
    vm("lm_head");
    if (g_bpf_v) bpf_join();
    CK(cudaMemsetAsync(best_v, 0, (size_t)NT * 8, s0));
    if (lsk) lsk_fix(NT, mixed_qv, logits_v, g_lsk, best_v);
    else k_argmax<<<dim3(128, NT), 256, 0, s0>>>(logits_v, n_vocab, best_v);
    if (lsk_scr && !samp_on && !lsk && !skp(SK_LM_HEAD)) lsk_probe(NT, mixed_qv, best_v);
    if (samp_on) sample_rows(logits_v, n_vocab, best_v, NT, pos_dev, 1, 1, nullptr);  // row i: token at pos + 1 + i
    if (!skp(SK_MTPKV) && (g_mtpkvb == 1 || g_mtpkvb == 3)) mtp_prep_v(NT, s0, toks_v, res_v, nullptr, nullptr, nullptr);  // reads mtp_hprev
    mk_join();  // g_mtpkvb 2: the side stream's batch is done before k_accept rewrites mtp_hprev
    k_accept<<<1, 256, 0, s0>>>(best_v, toks_v, NT, res_v, io_dev, cpos, dpos, mtp_h, mtp_hprev, pos_dev, cfg.max_ctx);
    if (n_gdn && gdncd_on()) k_gdn_ring_commit<<<n_gdn, 256, 0, s0>>>(gdn_ring, qkvz_v, io_dev, pos_dev, gdn_pend);
    else if (n_gdn) k_gdn_commit<<<dim3(32, 4, n_gdn), 128, 0, s0>>>(gdn_S, gdn_ring, qkvz_v, kvs_v, io_dev, pos_dev);
    vm("accept");
    if (!skp(SK_MTPKV)) {
        if (g_mtpkvb == 1 || g_mtpkvb == 3) mtp_kv_v(NT, s0, MkBuf{part_v, rstd_v, lo_fv, mixed_v, qkv_v, ki_raw_v, mixed_qv}, cpos);
        else for (int i = 1; i < NT; ++i) mtp_kv_row(toks_v + i, res_v + (size_t)(i - 1) * HCD, cpos + i);
    }
    vm("mtp_kv");
    // draft rows: row 0 always; row j >= 1 only while the chain confidence after row j-1 >= p_draft. In a graph each
    // row j >= 1 sits in a conditional node whose handle the confidence kernel of row j-1 sets (default 0 each launch,
    // so a skipped row also skips every later one). Without graphs all rows run and only the flags count.
    const int K = cfg.spec_k;
    if (!conf_on()) {  // thresholds 0: every pass computes spec_k drafts and verifies them all
        if (!skp(SK_DRAFTS)) for (int j = 0; j < K; ++j) mtp_draft_row(j);
        vm("drafts");
        CK(cudaMemcpyAsync(io_host, io_dev, IO_INTS * 4, cudaMemcpyDeviceToHost, s0));
        return;
    }
    const bool cond = capturing_v && cond_on();
    cudaGraphConditionalHandle hc[NTV + 1] = {};
    if (cond) {
        cudaStreamCaptureStatus st;
        cudaGraph_t cg;
#if CUDART_VERSION >= 13000
        CK(cudaStreamGetCaptureInfo(s0, &st, nullptr, &cg, nullptr, nullptr, nullptr));
#else
        CK(cudaStreamGetCaptureInfo(s0, &st, nullptr, &cg, nullptr, nullptr));
#endif
        for (int j = 1; j < K; ++j) CK(cudaGraphConditionalHandleCreate(&hc[j], cg, 0, cudaGraphCondAssignDefault));
    }
    draft_row_conf(0, hc[1], cond);
    for (int j = 1; j < K; ++j) {
        if (!cond) { draft_row_conf(j, 0, false); continue; }
        cudaStreamCaptureStatus st;
        cudaGraph_t cg;
        const cudaGraphNode_t* deps = nullptr;
        size_t nd = 0;
#if CUDART_VERSION >= 13000
        CK(cudaStreamGetCaptureInfo(s0, &st, nullptr, &cg, &deps, nullptr, &nd));
#else
        CK(cudaStreamGetCaptureInfo(s0, &st, nullptr, &cg, &deps, &nd));
#endif
        cudaGraphNodeParams np = {};
        np.type = cudaGraphNodeTypeConditional;
        np.conditional.handle = hc[j];
        np.conditional.type = cudaGraphCondTypeIf;
        np.conditional.size = 1;
        cudaGraphNode_t node;
#if CUDART_VERSION >= 13000
        CK(cudaGraphAddNode(&node, cg, deps, nullptr, nd, &np));
#else
        CK(cudaGraphAddNode(&node, cg, deps, nd, &np));
#endif
        cudaGraph_t body = np.conditional.phGraph_out[0];
#if CUDART_VERSION >= 13000
        CK(cudaStreamUpdateCaptureDependencies(s0, &node, nullptr, 1, cudaStreamSetCaptureDependencies));
#else
        CK(cudaStreamUpdateCaptureDependencies(s0, &node, 1, cudaStreamSetCaptureDependencies));
#endif
        CK(cudaStreamBeginCaptureToGraph(sb, body, nullptr, nullptr, 0, cudaStreamCaptureModeRelaxed));
        std::swap(s0, sb);  // the row's launches go to s0: capture them into the body
        draft_row_conf(j, hc[j + 1], j + 1 < K);
        std::swap(s0, sb);
        cudaGraph_t done;
        CK(cudaStreamEndCapture(sb, &done));
    }
    vm("drafts");
    CK(cudaMemcpyAsync(io_host, io_dev, IO_INTS * 4, cudaMemcpyDeviceToHost, s0));
}

// draft row j, then its confidence (k_conf sets the handle of row j+1 when use_h)
void Engine::Impl::draft_row_conf(int j, cudaGraphConditionalHandle h, bool use_h) {
    if (!skp(SK_DRAFTS)) mtp_draft_row(j);
    if (samp_on) {  // confidence: the sampled draft's probability in its kept set
        k_conf_s<<<1, 32, 0, s0>>>(samp_conf + j, j, cfg.spec_k, io_dev, conf_par, h, use_h ? 1 : 0);
        return;
    }
    k_sumexp<<<SUMEXP_BLOCKS, 256, 0, s0>>>(logits, draft_vocab, best_m, conf_part);
    k_conf<<<1, 32, 0, s0>>>(conf_part, j, cfg.spec_k, io_dev, conf_par, h, use_h ? 1 : 0);
}

// after a verify pass: drafts computed (row 0, then rows whose flag the previous row's confidence set); the first
// draft always goes into the next pass (even unlikely ones pay: checking one more token costs far less than a pass),
// the further ones while their chain confidence >= p_verify
int Engine::Impl::take_drafts() {
    const int K = cfg.spec_k;
    if (!conf_on()) {
        spec_rows += K;
        spec_drafts.assign(io_host + 2, io_host + 2 + K);
        return K;
    }
    int produced = 1;
    while (produced < K && io_host[IO_GO + produced] == 1) ++produced;
    spec_rows += produced;
    int n = 0;
    while (n < produced) {
        float c;
        memcpy(&c, &io_host[IO_CONF + n], 4);
        if (n > 0 && !(c >= cfg.spec_p_verify)) break;
        ++n;
    }
    spec_drafts.assign(io_host + 2, io_host + 2 + n);
    return n;
}

void Engine::Impl::drop_graphs() {
    CK(cudaSetDevice(cfg.dev0)); CK(cudaDeviceSynchronize());
    if (graph) { cudaGraphExecDestroy(graph); graph = nullptr; }
    for (int i = 0; i <= NTV; ++i) if (gv[i]) { cudaGraphExecDestroy(gv[i]); gv[i] = nullptr; }
    if (alt_graph) { cudaGraphExecDestroy(alt_graph); alt_graph = nullptr; }
    for (int i = 0; i <= NTV; ++i) if (alt_gv[i]) { cudaGraphExecDestroy(alt_gv[i]); alt_gv[i] = nullptr; }
    CK(cudaSetDevice(cfg.dev1)); CK(cudaDeviceSynchronize());
    if (graph1) { cudaGraphExecDestroy(graph1); graph1 = nullptr; }
    for (int i = 0; i <= NTV; ++i) if (gv1[i]) { cudaGraphExecDestroy(gv1[i]); gv1[i] = nullptr; }
    if (alt_graph1) { cudaGraphExecDestroy(alt_graph1); alt_graph1 = nullptr; }
    for (int i = 0; i <= NTV; ++i) if (alt_gv1[i]) { cudaGraphExecDestroy(alt_gv1[i]); alt_gv1[i] = nullptr; }
    CK(cudaSetDevice(cfg.dev0));
}

void Engine::Impl::swap_graphs() {
    std::swap(graph, alt_graph);
    std::swap(graph1, alt_graph1);
    for (int i = 0; i <= NTV; ++i) { std::swap(gv[i], alt_gv[i]); std::swap(gv1[i], alt_gv1[i]); }
}

void Engine::Impl::alloc_samp() {
    CK(cudaSetDevice(cfg.dev0));
    samp_dev = (SampPar*)dmalloc(sizeof(SampPar));
    samp_cand = (unsigned long long*)dmalloc((size_t)NTV * n_vocab * 8);
    samp_z = (unsigned long long*)dmalloc(NTV * 8);
    samp_cnt = (int*)dmalloc(NTV * 4);
    samp_conf = (float*)dmalloc(NTV * 4);
    samp_pos = (int*)dmalloc(16);
}

void Engine::Impl::sample_rows(const float* lg, int n, unsigned long long* best, int rows, const int* pos_p, int pos_add,
                               int pos_row, float* conf, const int* vmap) {
    k_samp_scan<<<dim3(rows > 1 ? 48 : 96, rows), 256, 0, s0>>>(lg, n, best, samp_dev, samp_cand, n_vocab, samp_cnt, samp_z);
    k_samp_pick<<<rows, 1024, 0, s0>>>(lg, n, best, samp_dev, pos_p, 0, pos_add, pos_row, samp_cand, n_vocab, samp_cnt,
                                       samp_z, conf, vmap);
}

// check of the sampling kernels on the last prefill position's logits: N samples per setting, varying the seed (fixed
// position) and then the position (fixed seed), against the exact distribution computed on the host in double
// (temperature, top_k, top_p in the HF / vLLM order). Fails on any token outside the kept set or |z| > 4 (chi-square).
int Engine::Impl::samp_test(int N) {
    CK(cudaSetDevice(cfg.dev0));
    if (!samp_dev) alloc_samp();
    std::vector<float> lg(n_vocab);
    CK(cudaMemcpy(lg.data(), logits, (size_t)n_vocab * 4, cudaMemcpyDeviceToHost));
    std::vector<int> ord(n_vocab);
    for (int i = 0; i < n_vocab; ++i) ord[i] = i;
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
    unsigned int u = 0;
    memcpy(&u, &lg[ord[0]], 4);
    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    const unsigned long long key0 = ((unsigned long long)u << 32) | (0xFFFFFFFFu - (unsigned)ord[0]);
    struct Set { float t, p; int k; };
    const Set sets[] = {{0.6f, 0.95f, 20}, {1.f, 1.f, 0}, {0.6f, 0.9f, 0}, {1.5f, 1.f, 50}, {1.f, 0.8f, 0}, {2.f, 0.99f, 0}};
    unsigned long long* db = (unsigned long long*)dmalloc((size_t)N * 8);
    SampPar* dp = (SampPar*)dmalloc((size_t)N * sizeof(SampPar));
    int* dq = (int*)dmalloc((size_t)N * 4);
    std::vector<SampPar> hp(N);
    std::vector<int> hq(N);
    std::vector<unsigned long long> hb(N, key0);
    int fails = 0;
    for (const Set& st : sets) for (int vary = 0; vary < 2; ++vary) {
        const double mx = lg[ord[0]];
        const size_t kk = st.k > 0 ? std::min<size_t>(st.k, n_vocab) : (size_t)n_vocab;
        std::vector<double> m(kk);
        double Z = 0;
        for (size_t i = 0; i < kk; ++i) { m[i] = exp(((double)lg[ord[i]] - mx) / st.t); Z += m[i]; }
        size_t ns = kk;
        if (st.p < 1.f) { double above = 0; ns = 0; while (ns < kk && above < (double)st.p * Z) above += m[ns++]; }
        double ZS = 0;
        for (size_t i = 0; i < ns; ++i) ZS += m[i];
        std::map<int, double> pr;
        for (size_t i = 0; i < ns; ++i) pr[ord[i]] = m[i] / ZS;
        for (int s = 0; s < N; ++s) {
            hp[s] = SampPar{1.f / st.t, st.p, st.k, 0, vary ? 777ull : 1000ull + (unsigned long long)s};
            hq[s] = vary ? 100 + s : 4242;
        }
        CK(cudaMemcpy(dp, hp.data(), (size_t)N * sizeof(SampPar), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dq, hq.data(), (size_t)N * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(db, hb.data(), (size_t)N * 8, cudaMemcpyHostToDevice));
        for (int s = 0; s < N; ++s) {
            k_samp_scan<<<dim3(96, 1), 256, 0, s0>>>(logits, n_vocab, db + s, dp + s, samp_cand, n_vocab, samp_cnt, samp_z);
            k_samp_pick<<<1, 1024, 0, s0>>>(logits, n_vocab, db + s, dp + s, dq + s, 0, 1, 0, samp_cand, n_vocab, samp_cnt,
                                            samp_z, nullptr, nullptr);
        }
        CK(cudaStreamSynchronize(s0));
        std::vector<unsigned long long> out(N);
        CK(cudaMemcpy(out.data(), db, (size_t)N * 8, cudaMemcpyDeviceToHost));
        std::map<int, int> cnt;
        int outside = 0;
        for (int s = 0; s < N; ++s) {
            const int v = (int)(0xFFFFFFFFu - (unsigned)(out[s] & 0xFFFFFFFFu));
            if (!pr.count(v)) ++outside;
            cnt[v]++;
        }
        double chi2 = 0, rest_e = 0, tv = 0;
        int df = -1, rest_c = 0;
        for (auto& kv : pr) {
            const double e = kv.second * N;
            const int c = cnt.count(kv.first) ? cnt[kv.first] : 0;
            tv += fabs(c / (double)N - kv.second);
            if (e >= 5) { chi2 += (c - e) * (c - e) / e; ++df; }
            else { rest_e += e; rest_c += c; }
        }
        if (rest_e >= 5) { chi2 += (rest_c - rest_e) * (rest_c - rest_e) / rest_e; ++df; }
        const double z = df > 0 ? (chi2 - df) / sqrt(2.0 * df) : 0.0;
        const bool ok = outside == 0 && fabs(z) <= 4.0;
        printf("samp-test T %.1f top_p %.2f top_k %-3d %-8s: kept %6zu, top prob %.3f; outside %d; chi2 %.1f / df %d (z %+.2f); TV %.4f %s\n",
               st.t, st.p, st.k, vary ? "by pos" : "by seed", ns, pr.count(ord[0]) ? pr[ord[0]] : 0.0, outside, chi2, df, z,
               tv / 2, ok ? "ok" : "FAIL");
        if (!ok) ++fails;
    }
    CK(cudaFree(db)); CK(cudaFree(dp)); CK(cudaFree(dq));
    printf(fails ? "SAMP TEST FAILED (%d)\n" : "samp test passed\n", fails);
    return fails ? 4 : 0;
}

// host side of one verify pass: inputs, launch (graphs per NT), wait. Returns the accepted draft count; io_host holds
// {a, bonus token, drafts...}. Updates pos and the token history.
int Engine::Impl::run_verify(const int* toks, int NT) {
    if (!mtp_on) throw std::runtime_error("speculative decoding needs the MTP head (cfg.mtp)");
    if (NT < 1 || NT > NTV) throw std::runtime_error("verify: bad token count");
    if (pos + NT + cfg.spec_k + 1 > cfg.max_ctx) throw std::runtime_error("context full");
    CK(cudaSetDevice(cfg.dev0));
    for (int t = 0; t < NT; ++t) {
        auto prev = [&](int k) -> int64_t {  // k-th token before toks[t] (k = 1, 2)
            const int i = t - k;
            if (i >= 0) return toks[i];
            const int hi = (int)hist.size() + i;
            return hi >= 0 ? hist[hi] : -1;
        };
        prepare_row(toks[t], prev(1), prev(2), in_host_v + (size_t)t * 2 * NE);
        toks_host[t] = toks[t];
    }
    toks_host[8] = spec_need0 ? pos : cfg.max_ctx;
    *pos_host = pos;
    *step_host = ++step_counter;
    const bool graphs = cfg.use_graphs && !dump;
    if (dump) { dumpbuf.clear(); taps.clear(); }
    if (graphs && prof && !gvp_built[NT]) {  // rebuild this token count's graphs with event nodes
        if (gv[NT]) { cudaGraphExecDestroy(gv[NT]); gv[NT] = nullptr; }
        if (gv1[NT]) { cudaGraphExecDestroy(gv1[NT]); gv1[NT] = nullptr; }
        gvp_built[NT] = true;
    }
    if (!graphs) marks.clear();
    if (graphs && !gv[NT]) {
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(s0, cudaStreamCaptureModeRelaxed));
        capturing_v = true;
        marks.clear();
        enqueue_v(NT);
        gv_marks[NT] = marks;
        marks.clear();
        capturing_v = false;
        CK(cudaStreamEndCapture(s0, &g));
        CK(cudaGraphInstantiate(&gv[NT], g, 0));
        if (cfg.verbose) { char w[48]; snprintf(w, sizeof w, "verify NT %d (5070 Ti)", NT); graph_census(w, g); }
        CK(cudaGraphDestroy(g));
        if (n_remote) {
            CK(cudaSetDevice(cfg.dev1));
            cudaGraph_t g1;
            CK(cudaStreamBeginCapture(s1, cudaStreamCaptureModeRelaxed));
            enqueue_v_dev1(NT);
            CK(cudaSetDevice(cfg.dev1));
            CK(cudaStreamEndCapture(s1, &g1));
            CK(cudaGraphInstantiate(&gv1[NT], g1, 0));
            CK(cudaGraphDestroy(g1));
            CK(cudaSetDevice(cfg.dev0));
        }
    }
    if (n_remote) {
        CK(cudaSetDevice(cfg.dev1));
        if (graphs) CK(cudaGraphLaunch(gv1[NT], s1));
        else enqueue_v_dev1(NT);
        cudaStreamQuery(s1);
        CK(cudaSetDevice(cfg.dev0));
    }
    if (graphs && hg_on) CK(cudaEventRecord(hg_ev[0], s0));
    if (graphs) CK(cudaGraphLaunch(gv[NT], s0));
    else enqueue_v(NT);
    if (graphs && hg_on) CK(cudaEventRecord(hg_ev[1], s0));
    CK(cudaStreamSynchronize(s0));
    if (n_remote) { CK(cudaSetDevice(cfg.dev1)); CK(cudaStreamSynchronize(s1)); CK(cudaSetDevice(cfg.dev0)); }
    if (graphs) hg_add();
    if (*xerr) { fprintf(stderr, "cross-GPU exchange timed out (seq %u)\n", *xerr); *xerr = 0; }
    if (prof) {
        const auto& mk = graphs ? gv_marks[NT] : marks;
        for (size_t i = 1; i < mk.size(); ++i) {
            float ms; CK(cudaEventElapsedTime(&ms, mk[i - 1].second, mk[i].second));
            prof_ms[mk[i].first] += ms;
        }
        if (mk.size() > 1) prof_vn[NT]++;
        marks.clear();
    }
    const int a = io_host[0];
    gdn_pend_host = gdncd_on() && n_gdn ? a : 0;
    for (int t = 0; t <= a; ++t) hist.push_back(toks[t]);
    pos += a + 1;
    spec_need0 = false;
    return a;
}

// ------------------------------------------------------------------ public API
Engine::Engine(const EngineConfig& cfg) : p_(new Impl(cfg)) {}
Engine::~Engine() = default;

void Engine::reset() {
    auto& p = *p_;
    CK(cudaSetDevice(p.cfg.dev0));
    CK(cudaDeviceSynchronize());
    CK(cudaMemset(p.gdn_S, 0, (size_t)p.max_slots * p.n_gdn * 32 * 128 * 128 * 4));
    if (p.gdn_pend) CK(cudaMemset(p.gdn_pend, 0, 4));
    p.gdn_pend_host = 0;
    CK(cudaMemset(p.gdn_ring, 0, (size_t)p.max_slots * p.n_gdn * 4 * 8192 * 4));
    CK(cudaMemset(p.ple_ring, 0, (size_t)p.max_slots * 16 * HCD * 4));
    if (p.mtp_on) CK(cudaMemset(p.mtp_hprev, 0, HCD * 4));  // h of "position -1" is zero
    p.pos = 0;
    p.hist.clear();
    p.ckpts.clear();
    for (auto& st : p.slot_st) { st.pos = 0; st.cur_tok = -1; st.hist.clear(); }
    p.mtp_slot0_synced = false;
    p.mtp_slot0_pos = 0;
    p.rope_off = 0;
    if (p.mrope_dev) {
        const int cap = p.cfg.max_ctx + Impl::MROPE_PAD;
        for (int s = 0; s < cap; ++s) p.mrope_host[s] = make_int4(s, s, s, 0);
        CK(cudaMemcpy(p.mrope_dev, p.mrope_host.data(), (size_t)cap * sizeof(int4), cudaMemcpyHostToDevice));
    }
    if (p.mrope_on) p.set_mrope(false);
    p.spec_need0 = true;
    p.spec_drafts.clear();
    p.spec_next = -1;
}

int Engine::max_slots() const { return p_->max_slots; }

void Engine::slot_reset(int slot) {
    auto& p = *p_;
    if (slot < 0 || slot >= p.max_slots) return;
    CK(cudaSetDevice(p.cfg.dev0));
    if (slot == 0) {
        p.gdn_flush();
        CK(cudaStreamSynchronize(p.s0));
        if (p.mtp_on) CK(cudaMemset(p.mtp_hprev, 0, HCD * 4));
        p.pos = 0;
        p.hist.clear();
        p.ckpts.clear();
        p.mtp_slot0_synced = false;
        p.mtp_slot0_pos = 0;
        p.spec_need0 = true;
        p.spec_drafts.clear();
        p.spec_next = -1;
    } else {
        CK(cudaStreamSynchronize(p.s0));
    }
    CK(cudaMemset(p.gdn_S_at(slot, 0), 0, (size_t)p.n_gdn * 32 * 128 * 128 * 4));
    CK(cudaMemset(p.gdn_ring_at(slot, 0), 0, (size_t)p.n_gdn * 4 * 8192 * 4));
    CK(cudaMemset(p.ple_ring_at(slot), 0, (size_t)16 * HCD * 4));
    auto& st = p.slot_st[slot];
    st.pos = 0;
    st.cur_tok = -1;
    st.hist.clear();
}

int Engine::slot_pos(int slot) const {
    const auto& p = *p_;
    if (slot < 0 || slot >= p.max_slots) return 0;
    return (slot == 0) ? p.pos : p.slot_st[slot].pos;
}

int Engine::slot_cur_tok(int slot) const {
    const auto& p = *p_;
    if (slot < 0 || slot >= p.max_slots) return -1;
    return p.slot_st[slot].cur_tok;
}

int Engine::slot_history(int slot, int* out, int cap) const {
    const auto& p = *p_;
    if (slot < 0 || slot >= p.max_slots) return 0;
    const auto& hv = (slot == 0) ? p.hist : p.slot_st[slot].hist;
    const int n = (int)hv.size();
    if (out && cap > 0 && n > 0) memcpy(out, hv.data(), (size_t)std::min(n, cap) * sizeof(int));
    return n;
}

bool Engine::slot_has_spec(int slot) const {
    const auto& p = *p_;
    return p.mtp_on && slot == 0 && p.mtp_slot0_synced && p.mtp_slot0_pos == p.pos;
}

void Engine::slot_set_sampling(int slot, float temperature, float top_p, int top_k, unsigned long long seed) {
    auto& p = *p_;
    if (slot < 0 || slot >= p.max_slots) return;
    if (temperature > 0.f && !(top_p > 0.f && top_p <= 1.f)) throw std::runtime_error("top_p must be in (0, 1]");
    if (temperature > 0.f && top_k < 0) throw std::runtime_error("top_k must be >= 0");
    auto& st = p.slot_st[slot];
    st.temp = temperature;
    st.top_p = top_p;
    st.top_k = top_k;
    st.seed = seed;
    if (slot == 0) set_sampling(temperature, top_p, top_k, seed);
}

int Engine::slot_fork(int src_slot, int dst_slot, int n_prefix) {
    auto& p = *p_;
    if (src_slot < 0 || src_slot >= p.max_slots || dst_slot < 0 || dst_slot >= p.max_slots) return -1;
    if (n_prefix < 0) return -1;
    if (n_prefix == 0) { slot_reset(dst_slot); return 0; }
    const int src_pos = (src_slot == 0) ? p.pos : p.slot_st[src_slot].pos;
    if (n_prefix > src_pos) return -1;

    // Because GDN/PLE have recurrent state, fork requires either n_prefix == src_pos (exact GPU D2D clone)
    // OR a saved checkpoint at n_prefix on slot 0!
    const Impl::Ckpt* ck = nullptr;
    if (n_prefix < src_pos) {
        if (src_slot == 0) {
            for (const auto& c : p.ckpts) if (c.pos == n_prefix) { ck = &c; break; }
        }
        if (!ck) return -1;
    }

    CK(cudaSetDevice(p.cfg.dev0));
    if (src_slot == 0 || dst_slot == 0) p.gdn_flush();
    CK(cudaStreamSynchronize(p.s0));

    const size_t sz_s = (size_t)p.n_gdn * 32 * 128 * 128 * 4;
    const size_t sz_r = (size_t)p.n_gdn * 4 * 8192 * 4;
    const size_t sz_p = (size_t)16 * HCD * 4;
    const size_t e_kv = p.cfg.kv8 ? 1 : 2;
    const size_t e_pool = p.cfg.pool16 ? 2 : 4;
    const size_t n_pool = (size_t)(n_prefix + 3) / 4;
    const size_t w_kv = (size_t)n_prefix * 512 * e_kv;
    const size_t p_kv = (size_t)p.cfg.max_ctx * 512 * e_kv;
    const size_t w_sc = p.cfg.kv8 ? (size_t)n_prefix * 16 * 2 : 0;
    const size_t p_sc = (size_t)p.cfg.max_ctx * 16 * 2;
    const size_t w_ip = n_pool * 128 * e_pool;
    const size_t p_ip = (size_t)(p.cfg.max_ctx / 4 + 1) * 128 * e_pool;
    const size_t w_ir_tail = (size_t)4 * 128 * 2;
    const size_t p_ir = (size_t)IDX_RAW_RING * 128 * 2;
    const int ir_slot0 = ((n_prefix - 1) & ~3) & IDX_RAW_MASK;

    if (ck) {
        const uint8_t* ptr = ck->buf.data();
        CK(cudaMemcpyAsync(p.gdn_S_at(dst_slot, 0), ptr, sz_s, cudaMemcpyHostToDevice, p.s0)); ptr += sz_s;
        CK(cudaMemcpyAsync(p.gdn_ring_at(dst_slot, 0), ptr, sz_r, cudaMemcpyHostToDevice, p.s0)); ptr += sz_r;
        CK(cudaMemcpyAsync(p.ple_ring_at(dst_slot), ptr, sz_p, cudaMemcpyHostToDevice, p.s0)); ptr += sz_p;
        if (p.mtp_on) ptr += (size_t)HCD * 4;
        if (p.n_attn) {
            CK(cudaMemcpy2DAsync((uint8_t*)p.idx_raw_at(dst_slot, 0) + (size_t)ir_slot0 * 128 * 2, p_ir,
                                 ptr, w_ir_tail, w_ir_tail, (size_t)p.n_attn, cudaMemcpyHostToDevice, p.s0));
        }
    } else if (src_slot != dst_slot) {
        CK(cudaMemcpyAsync(p.gdn_S_at(dst_slot, 0), p.gdn_S_at(src_slot, 0), sz_s, cudaMemcpyDeviceToDevice, p.s0));
        CK(cudaMemcpyAsync(p.gdn_ring_at(dst_slot, 0), p.gdn_ring_at(src_slot, 0), sz_r, cudaMemcpyDeviceToDevice, p.s0));
        CK(cudaMemcpyAsync(p.ple_ring_at(dst_slot), p.ple_ring_at(src_slot), sz_p, cudaMemcpyDeviceToDevice, p.s0));
        if (p.n_attn) {
            CK(cudaMemcpy2DAsync((uint8_t*)p.idx_raw_at(dst_slot, 0) + (size_t)ir_slot0 * 128 * 2, p_ir,
                                 (const uint8_t*)p.idx_raw_at(src_slot, 0) + (size_t)ir_slot0 * 128 * 2, p_ir,
                                 w_ir_tail, (size_t)p.n_attn, cudaMemcpyDeviceToDevice, p.s0));
        }
    }
    if (src_slot != dst_slot && p.n_attn) {
        const auto s_kv = p.kv_at_slot(src_slot, 0);
        const auto d_kv = p.kv_at_slot(dst_slot, 0);
        CK(cudaMemcpy2DAsync(d_kv.k, p_kv, s_kv.k, p_kv, w_kv, (size_t)p.n_attn, cudaMemcpyDeviceToDevice, p.s0));
        CK(cudaMemcpy2DAsync(d_kv.v, p_kv, s_kv.v, p_kv, w_kv, (size_t)p.n_attn, cudaMemcpyDeviceToDevice, p.s0));
        if (p.cfg.kv8) {
            CK(cudaMemcpy2DAsync(d_kv.ks, p_sc, s_kv.ks, p_sc, w_sc, (size_t)p.n_attn, cudaMemcpyDeviceToDevice, p.s0));
            CK(cudaMemcpy2DAsync(d_kv.vs, p_sc, s_kv.vs, p_sc, w_sc, (size_t)p.n_attn, cudaMemcpyDeviceToDevice, p.s0));
        }
        CK(cudaMemcpy2DAsync(p.pool_at_slot(dst_slot, 0), p_ip, p.pool_at_slot(src_slot, 0), p_ip, w_ip,
                             (size_t)p.n_attn, cudaMemcpyDeviceToDevice, p.s0));
    }
    CK(cudaStreamSynchronize(p.s0));

    const auto& shist = (src_slot == 0) ? p.hist : p.slot_st[src_slot].hist;
    auto& dst = p.slot_st[dst_slot];
    dst.hist.assign(shist.begin(), shist.begin() + n_prefix);
    dst.pos = n_prefix;
    dst.cur_tok = (n_prefix == src_pos) ? p.slot_st[src_slot].cur_tok : -1;
    if (dst_slot == 0) {
        p.pos = dst.pos;
        p.hist = dst.hist;
        p.ckpts.clear();
        p.mtp_slot0_synced = false;
        p.spec_need0 = true;
        p.spec_drafts.clear();
        p.spec_next = -1;
    }
    return n_prefix;
}

int Engine::slot_prefill_chunk(int slot, const int* toks, int n, int pos0, bool compute_logits, bool claim_spec) {
    auto& p = *p_;
    if (slot < 0 || slot >= p.max_slots || !toks || n <= 0) return -1;
    if (pos0 < 0 || pos0 + n > p.cfg.max_ctx) throw std::runtime_error("context full");
    if (pos0 == 0) slot_reset(slot);
    int nxt = 0;
    const int ch = std::max(1, std::min(TMAX, p.cfg.prefill_chunk));
    for (int i = 0; i < n; i += ch) {
        const int m = std::min(ch, n - i);
        const bool is_last = (i + m == n);
        nxt = p.prefill_chunk_slot(slot, toks + i, m, compute_logits && is_last, claim_spec);
    }
    return nxt;
}

int Engine::slot_decode_spec(int slot, int* out_toks, int max_emit) {
    auto& p = *p_;
    if (slot < 0 || slot >= p.max_slots || !out_toks || max_emit <= 0) return 0;
    auto& st = p.slot_st[slot];
    if (slot == 0 && p.pos != st.pos) { st.pos = p.pos; st.hist = p.hist; }
    if (st.cur_tok < 0 || st.pos >= p.cfg.max_ctx) return 0;

    if (slot == 0 && p.mtp_on && p.mtp_slot0_synced && p.mtp_slot0_pos == p.pos && max_emit >= p.cfg.spec_k + 1) {
        if (p.spec_next != st.cur_tok) spec_begin(st.cur_tok);
        const int n = spec_step(out_toks);
        st.pos = p.pos;
        st.hist = p.hist;
        st.cur_tok = p.spec_next;
        p.mtp_slot0_pos = p.pos;
        return n;
    }
    int tok = -1;
    const int got = decode_batch(&slot, 1, &tok);
    if (got <= 0 || tok < 0) return 0;
    out_toks[0] = tok;
    return 1;
}

int Engine::decode_batch(const int* slot_ids, int B, int* out_toks) {
    return p_->decode_batch_slots(slot_ids, B, out_toks);
}

int Engine::ckpt_save() {
    auto& p = *p_;
    if (p.pos <= 0) throw std::runtime_error("ckpt_save: position must be > 0");
    for (const auto& c : p.ckpts) if (c.pos == p.pos) return c.id;
    CK(cudaSetDevice(p.cfg.dev0));
    p.gdn_flush();
    CK(cudaStreamSynchronize(p.s0));
    const size_t sz_s = (size_t)p.n_gdn * 32 * 128 * 128 * 4;
    const size_t sz_r = (size_t)p.n_gdn * 4 * 8192 * 4;
    const size_t sz_p = (size_t)16 * HCD * 4;
    const size_t sz_m = p.mtp_on ? (size_t)HCD * 4 : 0;
    const size_t w_ir_tail = (size_t)4 * 128 * 2;
    const size_t sz_ir = ((size_t)p.n_attn + (p.mtp_on ? 1 : 0)) * w_ir_tail;
    const int ir_slot0 = ((p.pos - 1) & ~3) & IDX_RAW_MASK;
    Impl::Ckpt c;
    c.id = p.ckpt_next_id++;
    c.pos = p.pos;
    c.rope_off = p.rope_off;
    c.mrope_on = p.mrope_on;
    c.hist = p.hist;
    c.buf.resize(sz_s + sz_r + sz_p + sz_m + sz_ir);
    uint8_t* dst = c.buf.data();
    if (sz_s) CK(cudaMemcpy(dst, p.gdn_S, sz_s, cudaMemcpyDeviceToHost));
    dst += sz_s;
    if (sz_r) CK(cudaMemcpy(dst, p.gdn_ring, sz_r, cudaMemcpyDeviceToHost));
    dst += sz_r;
    CK(cudaMemcpy(dst, p.ple_ring, sz_p, cudaMemcpyDeviceToHost));
    dst += sz_p;
    if (sz_m) CK(cudaMemcpy(dst, p.mtp_hprev, sz_m, cudaMemcpyDeviceToHost));
    dst += sz_m;
    const size_t p_ir = (size_t)IDX_RAW_RING * 128 * 2;
    if (p.n_attn) {
        CK(cudaMemcpy2D(dst, w_ir_tail, (const uint8_t*)p.idx_raw + (size_t)ir_slot0 * 128 * 2, p_ir,
                        w_ir_tail, (size_t)p.n_attn, cudaMemcpyDeviceToHost));
        dst += (size_t)p.n_attn * w_ir_tail;
    }
    if (p.mtp_on) {
        CK(cudaMemcpy(dst, (const uint8_t*)p.raw_m + (size_t)ir_slot0 * 128 * 2, w_ir_tail, cudaMemcpyDeviceToHost));
    }
    const int id = c.id;
    p.ckpts.push_back(std::move(c));
    return id;
}

int Engine::ckpt_restore(int id) {
    auto& p = *p_;
    auto it = std::find_if(p.ckpts.begin(), p.ckpts.end(), [&](const Impl::Ckpt& c) { return c.id == id; });
    if (it == p.ckpts.end()) throw std::runtime_error("ckpt_restore: unknown or invalidated checkpoint id");
    if (it->pos > p.pos) throw std::runtime_error("ckpt_restore: checkpoint position past current position");
    CK(cudaSetDevice(p.cfg.dev0));
    CK(cudaDeviceSynchronize());
    if (p.gdn_pend) CK(cudaMemset(p.gdn_pend, 0, 4));
    p.gdn_pend_host = 0;
    const size_t sz_s = (size_t)p.n_gdn * 32 * 128 * 128 * 4;
    const size_t sz_r = (size_t)p.n_gdn * 4 * 8192 * 4;
    const size_t sz_p = (size_t)16 * HCD * 4;
    const size_t sz_m = p.mtp_on ? (size_t)HCD * 4 : 0;
    const size_t w_ir_tail = (size_t)4 * 128 * 2;
    const uint8_t* src = it->buf.data();
    if (sz_s) CK(cudaMemcpy(p.gdn_S, src, sz_s, cudaMemcpyHostToDevice));
    src += sz_s;
    if (sz_r) CK(cudaMemcpy(p.gdn_ring, src, sz_r, cudaMemcpyHostToDevice));
    src += sz_r;
    CK(cudaMemcpy(p.ple_ring, src, sz_p, cudaMemcpyHostToDevice));
    src += sz_p;
    if (sz_m) CK(cudaMemcpy(p.mtp_hprev, src, sz_m, cudaMemcpyHostToDevice));
    src += sz_m;
    const int rpos = it->pos;
    const int ir_slot0 = ((rpos - 1) & ~3) & IDX_RAW_MASK;
    const size_t p_ir = (size_t)IDX_RAW_RING * 128 * 2;
    if (p.n_attn) {
        CK(cudaMemcpy2D((uint8_t*)p.idx_raw + (size_t)ir_slot0 * 128 * 2, p_ir, src, w_ir_tail,
                        w_ir_tail, (size_t)p.n_attn, cudaMemcpyHostToDevice));
        src += (size_t)p.n_attn * w_ir_tail;
    }
    if (p.mtp_on) {
        CK(cudaMemcpy((uint8_t*)p.raw_m + (size_t)ir_slot0 * 128 * 2, src, w_ir_tail, cudaMemcpyHostToDevice));
    }
    p.pos = rpos;
    p.hist = it->hist;
    p.rope_off = it->rope_off;
    if (p.mrope_dev) {
        const int cap = p.cfg.max_ctx + Impl::MROPE_PAD;
        for (int s = rpos; s < cap; ++s) p.mrope_host[s] = make_int4(s + p.rope_off, s + p.rope_off, s + p.rope_off, 0);
        CK(cudaMemcpy(p.mrope_dev + rpos, p.mrope_host.data() + rpos, (size_t)(cap - rpos) * sizeof(int4),
                      cudaMemcpyHostToDevice));
    }
    if (p.mrope_on != it->mrope_on) p.set_mrope(it->mrope_on);
    p.spec_need0 = true;
    p.spec_drafts.clear();
    p.spec_next = -1;
    // any checkpoint deeper than rpos will be invalidated as soon as slots >= rpos are overwritten
    p.ckpts.erase(std::remove_if(p.ckpts.begin(), p.ckpts.end(), [&](const Impl::Ckpt& c) { return c.pos > rpos; }),
                  p.ckpts.end());
    return rpos;
}

void Engine::ckpt_drop(int id) {
    auto& p = *p_;
    p.ckpts.erase(std::remove_if(p.ckpts.begin(), p.ckpts.end(), [&](const Impl::Ckpt& c) { return c.id == id; }),
                  p.ckpts.end());
}

void Engine::ckpt_clear() { p_->ckpts.clear(); }

int Engine::sess_save(int id) {
    auto& p = *p_;
    if (p.pos <= 0) throw std::runtime_error("sess_save: position must be > 0");
    CK(cudaSetDevice(p.cfg.dev0));
    p.gdn_flush();
    CK(cudaStreamSynchronize(p.s0));

    const int npos = p.pos;
    const size_t sz_s = (size_t)p.n_gdn * 32 * 128 * 128 * 4;
    const size_t sz_r = (size_t)p.n_gdn * 4 * 8192 * 4;
    const size_t sz_p = (size_t)16 * HCD * 4;
    const size_t sz_m = p.mtp_on ? (size_t)HCD * 4 : 0;
    const size_t e_kv = p.cfg.kv8 ? 1 : 2;
    const size_t e_pool = p.cfg.pool16 ? 2 : 4;
    const size_t n_pool = (size_t)(npos + 3) / 4;
    const size_t w_kv = (size_t)npos * 512 * e_kv, p_kv = (size_t)p.cfg.max_ctx * 512 * e_kv;
    const size_t w_sc = p.cfg.kv8 ? (size_t)npos * 16 * 2 : 0, p_sc = (size_t)p.cfg.max_ctx * 16 * 2;
    const size_t w_ir_tail = (size_t)4 * 128 * 2, p_ir = (size_t)IDX_RAW_RING * 128 * 2;
    const int ir_slot0 = ((npos - 1) & ~3) & IDX_RAW_MASK;
    const size_t w_ip = n_pool * 128 * e_pool, p_ip = (size_t)(p.cfg.max_ctx / 4 + 1) * 128 * e_pool;
    const size_t total = p.state_bytes_for(npos);

    Impl::Session* slot = nullptr;
    if (id > 0) {
        auto it = std::find_if(p.sessions.begin(), p.sessions.end(), [&](const Impl::Session& s) { return s.id == id; });
        if (it != p.sessions.end()) slot = &*it;
    }
    if (!slot) {
        p.sessions.emplace_back();
        slot = &p.sessions.back();
        slot->id = (id > 0) ? id : p.sess_next_id++;
        if (slot->id >= p.sess_next_id) p.sess_next_id = slot->id + 1;
    }
    slot->pos = npos;
    slot->rope_off = p.rope_off;
    slot->mrope_on = p.mrope_on;
    slot->hist = p.hist;
    // Preserve up to 3 checkpoints (earliest pinned/sys + 2 most recent) for fast rollback after RAM restore
    slot->ckpts.clear();
    if (!p.ckpts.empty()) {
        std::vector<const Impl::Ckpt*> valid;
        for (const auto& c : p.ckpts) if (c.pos <= npos) valid.push_back(&c);
        std::sort(valid.begin(), valid.end(), [](const Impl::Ckpt* a, const Impl::Ckpt* b) { return a->pos < b->pos; });
        if (valid.size() <= 3) {
            for (const auto* c : valid) slot->ckpts.push_back(*c);
        } else {
            slot->ckpts.push_back(*valid.front());
            slot->ckpts.push_back(*valid[valid.size() - 2]);
            slot->ckpts.push_back(*valid.back());
        }
    }
    if (p.mrope_on && (int)p.mrope_host.size() >= npos)
        slot->mrope.assign(p.mrope_host.begin(), p.mrope_host.begin() + npos);
    else
        slot->mrope.clear();
    slot->buf.resize(total);

    uint8_t* dst = slot->buf.data();
    auto cp = [&](const void* src, size_t n) {
        if (n) { CK(cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToHost, p.s0)); dst += n; }
    };
    auto cp2d = [&](const void* src, size_t pitch, size_t width, size_t rows) {
        if (width && rows) {
            CK(cudaMemcpy2DAsync(dst, width, src, pitch, width, rows, cudaMemcpyDeviceToHost, p.s0));
            dst += width * rows;
        }
    };
    cp(p.gdn_S, sz_s);
    cp(p.gdn_ring, sz_r);
    cp(p.ple_ring, sz_p);
    cp(p.mtp_hprev, sz_m);
    cp2d(p.kc, p_kv, w_kv, (size_t)p.n_attn);
    cp2d(p.vc, p_kv, w_kv, (size_t)p.n_attn);
    if (p.cfg.kv8) {
        cp2d(p.kcs, p_sc, w_sc, (size_t)p.n_attn);
        cp2d(p.vcs, p_sc, w_sc, (size_t)p.n_attn);
    }
    cp2d((const uint8_t*)p.idx_raw + (size_t)ir_slot0 * 128 * 2, p_ir, w_ir_tail, (size_t)p.n_attn);
    cp2d(p.idx_pool, p_ip, w_ip, (size_t)p.n_attn);
    if (p.mtp_on) {
        cp(p.kc_m, w_kv);
        cp(p.vc_m, w_kv);
        if (p.cfg.kv8) {
            cp(p.kcs_m, w_sc);
            cp(p.vcs_m, w_sc);
        }
        cp((const uint8_t*)p.raw_m + (size_t)ir_slot0 * 128 * 2, w_ir_tail);
        cp(p.pool_m, w_ip);
    }
    CK(cudaStreamSynchronize(p.s0));
    return slot->id;
}

int Engine::sess_load(int id) {
    auto& p = *p_;
    auto it = std::find_if(p.sessions.begin(), p.sessions.end(), [&](const Impl::Session& s) { return s.id == id; });
    if (it == p.sessions.end()) throw std::runtime_error("sess_load: unknown session id");
    const Impl::Session& slot = *it;
    if (slot.pos <= 0 || slot.pos > p.cfg.max_ctx) throw std::runtime_error("sess_load: session position out of range");

    CK(cudaSetDevice(p.cfg.dev0));
    CK(cudaDeviceSynchronize());
    if (p.gdn_pend) CK(cudaMemset(p.gdn_pend, 0, 4));
    p.gdn_pend_host = 0;

    const int rpos = slot.pos;
    const size_t sz_s = (size_t)p.n_gdn * 32 * 128 * 128 * 4;
    const size_t sz_r = (size_t)p.n_gdn * 4 * 8192 * 4;
    const size_t sz_p = (size_t)16 * HCD * 4;
    const size_t sz_m = p.mtp_on ? (size_t)HCD * 4 : 0;
    const size_t e_kv = p.cfg.kv8 ? 1 : 2;
    const size_t e_pool = p.cfg.pool16 ? 2 : 4;
    const size_t n_pool = (size_t)(rpos + 3) / 4;
    const size_t w_kv = (size_t)rpos * 512 * e_kv, p_kv = (size_t)p.cfg.max_ctx * 512 * e_kv;
    const size_t w_sc = p.cfg.kv8 ? (size_t)rpos * 16 * 2 : 0, p_sc = (size_t)p.cfg.max_ctx * 16 * 2;
    const size_t w_ir_tail = (size_t)4 * 128 * 2, p_ir = (size_t)IDX_RAW_RING * 128 * 2;
    const int ir_slot0 = ((rpos - 1) & ~3) & IDX_RAW_MASK;
    const size_t w_ip = n_pool * 128 * e_pool, p_ip = (size_t)(p.cfg.max_ctx / 4 + 1) * 128 * e_pool;

    const uint8_t* src = slot.buf.data();
    auto cp = [&](void* dst, size_t n) {
        if (n) { CK(cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, p.s0)); src += n; }
    };
    auto cp2d = [&](void* dst, size_t pitch, size_t width, size_t rows) {
        if (width && rows) {
            CK(cudaMemcpy2DAsync(dst, pitch, src, width, width, rows, cudaMemcpyHostToDevice, p.s0));
            src += width * rows;
        }
    };
    cp(p.gdn_S, sz_s);
    cp(p.gdn_ring, sz_r);
    cp(p.ple_ring, sz_p);
    cp(p.mtp_hprev, sz_m);
    cp2d(p.kc, p_kv, w_kv, (size_t)p.n_attn);
    cp2d(p.vc, p_kv, w_kv, (size_t)p.n_attn);
    if (p.cfg.kv8) {
        cp2d(p.kcs, p_sc, w_sc, (size_t)p.n_attn);
        cp2d(p.vcs, p_sc, w_sc, (size_t)p.n_attn);
    }
    cp2d((uint8_t*)p.idx_raw + (size_t)ir_slot0 * 128 * 2, p_ir, w_ir_tail, (size_t)p.n_attn);
    cp2d(p.idx_pool, p_ip, w_ip, (size_t)p.n_attn);
    if (p.mtp_on) {
        cp(p.kc_m, w_kv);
        cp(p.vc_m, w_kv);
        if (p.cfg.kv8) {
            cp(p.kcs_m, w_sc);
            cp(p.vcs_m, w_sc);
        }
        cp((uint8_t*)p.raw_m + (size_t)ir_slot0 * 128 * 2, w_ir_tail);
        cp(p.pool_m, w_ip);
    }
    CK(cudaStreamSynchronize(p.s0));

    p.pos = rpos;
    p.hist = slot.hist;
    p.rope_off = slot.rope_off;
    if (slot.mrope_on) {
        const int cap = p.cfg.max_ctx + Impl::MROPE_PAD;
        if (!p.mrope_dev) {
            CK(cudaMalloc(&p.mrope_dev, (size_t)cap * sizeof(int4)));
            p.mrope_host.resize(cap);
        }
        for (int s = 0; s < rpos && s < (int)slot.mrope.size(); ++s) p.mrope_host[s] = slot.mrope[s];
        for (int s = rpos; s < cap; ++s) p.mrope_host[s] = make_int4(s + p.rope_off, s + p.rope_off, s + p.rope_off, 0);
        CK(cudaMemcpy(p.mrope_dev, p.mrope_host.data(), (size_t)cap * sizeof(int4), cudaMemcpyHostToDevice));
        if (!p.mrope_on) p.set_mrope(true);
    } else {
        if (p.mrope_on) p.set_mrope(false);
        if (p.mrope_dev) {
            const int cap = p.cfg.max_ctx + Impl::MROPE_PAD;
            for (int s = 0; s < cap; ++s) p.mrope_host[s] = make_int4(s, s, s, 0);
            CK(cudaMemcpy(p.mrope_dev, p.mrope_host.data(), (size_t)cap * sizeof(int4), cudaMemcpyHostToDevice));
        }
    }
    p.spec_need0 = true;
    p.spec_drafts.clear();
    p.spec_next = -1;
    p.ckpts = slot.ckpts;
    return rpos;
}

void Engine::sess_drop(int id) {
    auto& p = *p_;
    p.sessions.erase(std::remove_if(p.sessions.begin(), p.sessions.end(), [&](const Impl::Session& s) { return s.id == id; }),
                     p.sessions.end());
}

void Engine::sess_clear() { p_->sessions.clear(); }

int64_t Engine::sess_bytes(int id) const {
    const auto& p = *p_;
    auto sbytes = [](const Impl::Session& s) {
        int64_t b = (int64_t)s.buf.size();
        for (const auto& c : s.ckpts) b += (int64_t)c.buf.size();
        return b;
    };
    if (id == 0) return (int64_t)p.state_bytes_for(p.pos);
    if (id < 0) {
        int64_t tot = 0;
        for (const auto& s : p.sessions) tot += sbytes(s);
        return tot;
    }
    for (const auto& s : p.sessions) if (s.id == id) return sbytes(s);
    return 0;
}

void Engine::step_launch(int token) {
    auto& p = *p_;
    if (p.pos >= p.cfg.max_ctx) throw std::runtime_error("context full");
    p.spec_need0 = true;  // the next position's MTP entry is not written by a plain step
    CK(cudaSetDevice(p.cfg.dev0));
    p.gdn_flush();
    p.prepare_inputs(token);
    if (p.dump) { p.dumpbuf.clear(); p.taps.clear(); }
    const bool graphs = p.cfg.use_graphs && !p.dump;
    if (graphs && p.prof && !p.graph_prof_built) {
        // rebuild the graphs with event-record nodes between kernels
        if (p.graph) { cudaGraphExecDestroy(p.graph); p.graph = nullptr; }
        if (p.graph1) { cudaGraphExecDestroy(p.graph1); p.graph1 = nullptr; }
        p.graph_prof_built = true;
    }
    if (graphs) {
        if (!p.graph) {
            p.use_flags_now = true;
            cudaGraph_t g;
            CK(cudaStreamBeginCapture(p.s0, cudaStreamCaptureModeRelaxed));
            p.marks.clear();
            p.enqueue(false);
            p.graph_marks = p.marks;
            p.marks.clear();
            CK(cudaStreamEndCapture(p.s0, &g));
            CK(cudaGraphInstantiate(&p.graph, g, 0));
            if (p.cfg.verbose) graph_census("step (5070 Ti)", g);
            CK(cudaGraphDestroy(g));
            if (p.n_remote) {
                CK(cudaSetDevice(p.cfg.dev1));
                cudaGraph_t g1;
                CK(cudaStreamBeginCapture(p.s1, cudaStreamCaptureModeRelaxed));
                p.enqueue_dev1();
                CK(cudaSetDevice(p.cfg.dev1));
                CK(cudaStreamEndCapture(p.s1, &g1));
                CK(cudaGraphInstantiate(&p.graph1, g1, 0));
                if (p.cfg.verbose) graph_census("step (3070)", g1);
                CK(cudaGraphDestroy(g1));
                CK(cudaSetDevice(p.cfg.dev0));
            }
        }
        if (p.graph1) {
            CK(cudaSetDevice(p.cfg.dev1));
            CK(cudaGraphLaunch(p.graph1, p.s1));
            cudaStreamQuery(p.s1);  // flush the WDDM queue so dev1 is waiting before dev0 needs it
            CK(cudaSetDevice(p.cfg.dev0));
        }
        if (p.hg_on) CK(cudaEventRecord(p.hg_ev[0], p.s0));
        CK(cudaGraphLaunch(p.graph, p.s0));
        if (p.hg_on) CK(cudaEventRecord(p.hg_ev[1], p.s0));
    } else {
        p.use_flags_now = false;
        p.enqueue(p.dump);
    }
    p.last_graphs = graphs;
}

int Engine::step_wait(float* logits_out) {
    auto& p = *p_;
    const bool graphs = p.last_graphs;
    CK(cudaStreamSynchronize(p.s0));
    if (p.graph1 && graphs) { CK(cudaSetDevice(p.cfg.dev1)); CK(cudaStreamSynchronize(p.s1)); CK(cudaSetDevice(p.cfg.dev0)); }
    if (graphs) p.hg_add();
    if (*p.xerr) { fprintf(stderr, "cross-GPU exchange timed out (seq %u)\n", *p.xerr); *p.xerr = 0; }
    if (p.prof) {
        if (graphs) { p.marks = p.graph_marks; p.prof_collect(); p.graph_marks = p.marks.empty() ? p.graph_marks : p.graph_marks; }
        else p.prof_collect();
    }
    if (logits_out) CK(cudaMemcpy(logits_out, p.logits, (size_t)p.n_vocab * 4, cudaMemcpyDeviceToHost));
    p.pos++;
    unsigned long long k = *p.best_host;
    const int nxt = (int)(0xFFFFFFFFu - (unsigned)(k & 0xFFFFFFFFu));
    if (!p.slot_st.empty()) {
        p.slot_st[0].pos = p.pos;
        p.slot_st[0].hist = p.hist;
        p.slot_st[0].cur_tok = nxt;
    }
    if (p.mtp_on && p.mtp_slot0_synced && p.mtp_slot0_pos + 1 == p.pos) p.mtp_slot0_pos = p.pos;
    return nxt;
}

int Engine::step(int token, float* logits_out) {
    if (logits_out && p_->lms_r0 > 0) {  // the caller wants every logit: the LM head back on the main card alone
        p_->drop_graphs();
        p_->lms_r0 = 0;
        p_->lms_now = false;
    }
    step_launch(token);
    return step_wait(logits_out);
}

int Engine::prefill(const std::vector<int>& tokens) {
    auto& p = *p_;
    if (p.pos + (int)tokens.size() > p.cfg.max_ctx) throw std::runtime_error("context full");
    int nxt = -1;
    const int ch = std::max(1, std::min(TMAX, p.cfg.prefill_chunk));
    for (size_t i = 0; i < tokens.size(); i += ch) {
        const int n = (int)std::min<size_t>(ch, tokens.size() - i);
        nxt = p.prefill_chunk(tokens.data() + i, n);
    }
    return nxt;
}
int Engine::position() const { return p_->pos; }

void Engine::Impl::set_mrope(bool on) {
    CK(cudaSetDevice(cfg.dev0));
    CK(cudaDeviceSynchronize());
    const int4* ptr = on ? mrope_dev : nullptr;
    CK(cudaMemcpyToSymbol(g_mrope, &ptr, sizeof(ptr)));
    mrope_on = on;
}

bool Engine::has_vision() const { return p_->vis != nullptr; }
int Engine::vision_cell() const { return p_->vis ? p_->vis->cell() : 0; }

void Engine::encode_image(const uint8_t* rgb, int H, int W, float* out) {
    auto& p = *p_;
    if (!p.vis) throw std::runtime_error("no vision encoder loaded (set mmproj)");
    p.vis->encode(rgb, H, W, out);
    CK(cudaSetDevice(p.cfg.dev0));
}

int Engine::prefill_mm(const int* tokens, int n, const float* emb, const int* img, int n_img) {
    auto& p = *p_;
    if (n <= 0) throw std::runtime_error("empty prompt");
    if (p.pos + n > p.cfg.max_ctx) throw std::runtime_error("context full");
    // embedding row and rope position (t, h, w) of every token
    std::vector<int> row(n, -1);
    std::vector<int4> rp(n);
    int off = p.rope_off, r = 0, ii = 0;
    for (int t = 0; t < n;) {
        const int q = p.pos + t + off;  // a text token's position, or an image's time position
        if (ii < n_img && img[3 * ii] == t) {
            const int gh = img[3 * ii + 1], gw = img[3 * ii + 2], cnt = gh * gw;
            if (gh <= 0 || gw <= 0 || t + cnt > n) throw std::runtime_error("image token run out of range");
            for (int k = 0; k < cnt; ++k) {
                row[t + k] = r++;
                rp[t + k] = make_int4(q, q + k / gw, q + k % gw, 0);
            }
            off += std::max(gh, gw) - cnt;
            t += cnt;
            ++ii;
        } else {
            if (ii < n_img && img[3 * ii] < t) throw std::runtime_error("image runs not in prompt order");
            rp[t] = make_int4(q, q, q, 0);
            ++t;
        }
    }
    if (ii != n_img) throw std::runtime_error("image run start out of range");
    if (n_img > 0 || p.mrope_on) {
        CK(cudaSetDevice(p.cfg.dev0));
        const int cap = p.cfg.max_ctx + Impl::MROPE_PAD;
        if (!p.mrope_dev) {
            CK(cudaMalloc(&p.mrope_dev, (size_t)cap * sizeof(int4)));
            p.mrope_host.resize(cap);
            for (int s = 0; s < cap; ++s) p.mrope_host[s] = make_int4(s, s, s, 0);
            CK(cudaMemcpy(p.mrope_dev, p.mrope_host.data(), (size_t)cap * sizeof(int4), cudaMemcpyHostToDevice));
        }
        // this prompt's positions, then every later slot (text continues at slot + off)
        for (int t = 0; t < n; ++t) p.mrope_host[p.pos + t] = rp[t];
        for (int s = p.pos + n; s < cap; ++s) p.mrope_host[s] = make_int4(s + off, s + off, s + off, 0);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(p.mrope_dev + p.pos, p.mrope_host.data() + p.pos, (size_t)(cap - p.pos) * sizeof(int4),
                      cudaMemcpyHostToDevice));
        if (!p.mrope_on) p.set_mrope(true);
    }
    p.rope_off = off;
    int nxt = -1;
    const int ch = std::max(1, std::min(TMAX, p.cfg.prefill_chunk));
    for (int i = 0; i < n; i += ch) {
        const int m = std::min(ch, n - i);
        nxt = p.prefill_chunk(tokens + i, m, emb, row.data() + i);
    }
    return nxt;
}

void Engine::spec_begin(int next) {
    auto& p = *p_;
    p.spec_next = next;
    p.spec_drafts.clear();
    p.spec_drafted = p.spec_accepted = 0;
    p.spec_passes = p.spec_verified = p.spec_rows = 0;
    memset(p.spec_hist, 0, sizeof(p.spec_hist));
    if (!p.spec_dump)
        if (const char* e = getenv("WHIZZFER_SPEC_DUMP")) p.spec_dump = fopen(e, "a");
    if (p.spec_dump) { fprintf(p.spec_dump, "# begin\n"); fflush(p.spec_dump); }
}
int Engine::spec_step(int* out) {
    auto& p = *p_;
    const int K = p.cfg.spec_k;
    if (p.spec_next < 0) throw std::runtime_error("spec_step before spec_begin");
    if (p.pos + 2 * K + 3 >= p.cfg.max_ctx) {  // near the end of the context: plain steps
        const int nxt = step(p.spec_next);
        p.spec_need0 = true;
        p.spec_drafts.clear();
        out[0] = p.spec_next = nxt;
        return 1;
    }
    int toks[NTV];
    toks[0] = p.spec_next;
    int NT = 1;
    for (int d : p.spec_drafts) {
        if (p.spec_rand) { p.rng ^= p.rng << 13; p.rng ^= p.rng >> 7; p.rng ^= p.rng << 17; d = (int)(p.rng % 150000ull); }
        toks[NT++] = d;
    }
    const int a = p.run_verify(toks, NT);
    p.spec_passes++;
    p.spec_verified += NT;
    p.spec_drafted += NT - 1;
    p.spec_accepted += a;
    p.spec_hist[NT][a]++;
    if (p.spec_dump) {
        fprintf(p.spec_dump, "%d %d", NT, a);
        for (int i = 0; i < NT - 1; ++i) fprintf(p.spec_dump, " %.6g", p.dump_conf[i]);
        fprintf(p.spec_dump, "\n");
    }
    for (int t = 1; t <= a; ++t) out[t - 1] = toks[t];
    out[a] = p.io_host[1];
    p.spec_next = p.io_host[1];
    if (p.spec_dump) for (int i = 0; i < NTV - 1; ++i) memcpy(&p.dump_conf[i], &p.io_host[IO_CONF + i], 4);
    p.take_drafts();
    return a + 1;
}
int Engine::verify(const int* toks, int NT, float* logits, int* drafts_out) {
    auto& p = *p_;
    const int a = p.run_verify(toks, NT);
    if (logits) CK(cudaMemcpy(logits, p.logits_v, (size_t)NT * p.n_vocab * 4, cudaMemcpyDeviceToHost));
    if (drafts_out) for (int j = 0; j < p.cfg.spec_k; ++j) drafts_out[j] = p.io_host[2 + j];
    p.spec_next = p.io_host[1];
    p.take_drafts();
    return a;
}
void Engine::spec_resync() { p_->spec_need0 = true; }
void Engine::set_spec_random_drafts(bool on) { p_->spec_rand = on; }
int Engine::spec_k() const { return p_->cfg.spec_k; }
double Engine::spec_accept_rate() const {
    return p_->spec_drafted ? (double)p_->spec_accepted / (double)p_->spec_drafted : 0.0;
}
void Engine::set_spec_thresholds(float p_draft, float p_verify) {
    auto& p = *p_;
    const bool ck0 = p.conf_on(), c0 = p.cond_on();
    p.cfg.spec_p_draft = p_draft;
    p.cfg.spec_p_verify = p_verify;
    if ((ck0 != p.conf_on() || c0 != p.cond_on()) && p.mtp_on) p.drop_graphs();  // the verify graphs bake these in
    if (p.conf_par) {
        const float par[4] = {p_draft, 0.f, 0.f, 0.f};
        CK(cudaSetDevice(p.cfg.dev0));
        CK(cudaMemcpy(p.conf_par, par, sizeof par, cudaMemcpyHostToDevice));
    }
}
int Engine::moe_test() { return p_->moe_test(); }
void Engine::set_sampling(float temperature, float top_p, int top_k, unsigned long long seed) {
    auto& p = *p_;
    const bool on = temperature > 0.f;
    if (on && !(top_p > 0.f && top_p <= 1.f)) throw std::runtime_error("top_p must be in (0, 1]");
    if (on && top_k < 0) throw std::runtime_error("top_k must be >= 0");
    if (on && !(temperature >= 1e-3f && temperature <= 100.f)) throw std::runtime_error("temperature must be in [0.001, 100] (0: greedy)");
    CK(cudaSetDevice(p.cfg.dev0));
    if (on && !p.samp_dev) p.alloc_samp();
    if (p.samp_on != on) { p.swap_graphs(); p.samp_on = on; }  // each mode keeps its own captured graphs
    if (!p.slot_st.empty()) {
        p.slot_st[0].temp = temperature;
        p.slot_st[0].top_p = top_p;
        p.slot_st[0].top_k = top_k;
        p.slot_st[0].seed = seed;
    }
    {  // the LM head split gives the second card's rows only as their top LMS_K: greedy and 0 < top_k <= LMS_K
        const bool lms = p.lms_r0 > 0 && (!on || (top_k > 0 && top_k <= LMS_K));
        if (lms != p.lms_now) { p.drop_graphs(); p.lms_now = lms; }
    }
    if (!on) return;
    p.samp_host = SampPar{1.f / temperature, top_p, top_k, 0, seed};
    CK(cudaStreamSynchronize(p.s0));
    CK(cudaMemcpyAsync(p.samp_dev, &p.samp_host, sizeof(SampPar), cudaMemcpyHostToDevice, p.s0));
    CK(cudaStreamSynchronize(p.s0));
}
int Engine::samp_test(int N) { return p_->samp_test(N); }
void Engine::set_spec(int k, float p_draft, float p_verify) {
    auto& p = *p_;
    if (!p.mtp_on) throw std::runtime_error("drafting needs the MTP head (load with mtp)");
    if (k < 1 || k > NTV - 1) throw std::runtime_error("spec_k must be 1.." + std::to_string(NTV - 1));
    if (k != p.cfg.spec_k) {
        p.cfg.spec_k = k;
        p.drop_graphs();  // the verify graphs bake in the number of draft rows
        if ((int)p.spec_drafts.size() > k) p.spec_drafts.resize(k);
    }
    set_spec_thresholds(p_draft, p_verify);
}
void Engine::set_route_stats(bool on) {
    auto& p = *p_;
    CK(cudaSetDevice(p.cfg.dev0));
    if (on && !p.rstat) p.rstat = (int*)dmalloc((size_t)p.n_layer * NEXP * 4);
    if (on) CK(cudaMemset(p.rstat, 0, (size_t)p.n_layer * NEXP * 4));
    if (on != p.rstat_on) p.drop_graphs();  // recaptured with or without the counting kernels
    p.rstat_on = on;
}
void Engine::write_route_stats(const char* path) {
    auto& p = *p_;
    if (!p.rstat) return;
    CK(cudaSetDevice(p.cfg.dev0));
    CK(cudaDeviceSynchronize());
    std::vector<int> c((size_t)p.n_layer * NEXP);
    CK(cudaMemcpy(c.data(), p.rstat, c.size() * 4, cudaMemcpyDeviceToHost));
    FILE* f = fopen(path, "wb");
    if (!f) return;
    for (int il = 0; il < p.n_layer; ++il) {
        for (int e = 0; e < NEXP; ++e) fprintf(f, e ? " %d" : "%d", c[(size_t)il * NEXP + e]);
        fprintf(f, "\n");
    }
    fclose(f);
}
void Engine::set_route_dump(bool on) {
    auto& p = *p_;
    p.rdump_on = on;
    if (on) p.rdump.clear();
}
// binary: int32 n_layer, int32 n_tok, then n_layer x n_tok x 8 int32 expert ids (token order of the prefill calls)
void Engine::write_route_dump(const char* path) {
    auto& p = *p_;
    FILE* f = fopen(path, "wb");
    if (!f) return;
    const int nl = (int)p.rdump.size(), nt = nl ? (int)(p.rdump[0].size() / 8) : 0;
    fwrite(&nl, 4, 1, f); fwrite(&nt, 4, 1, f);
    for (const auto& rd : p.rdump) fwrite(rd.data(), 4, (size_t)nt * 8, f);
    fclose(f);
}
void Engine::xstat_reset() {
    const unsigned long long z[4] = {0, 0, 0, 0};
    for (int dv : {p_->cfg.dev1, p_->cfg.dev0}) {
        if (dv != p_->cfg.dev0 && !p_->n_remote) continue;
        CK(cudaSetDevice(dv));
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpyToSymbol(d_xstat, z, sizeof(z)));
    }
    p_->hg_gpu = 0;
    if (p_->lsk_st) CK(cudaMemset(p_->lsk_st, 0, LSK_NST * 8));
}
void Engine::lsk_report() {
    auto& p = *p_;
    if (!p.lsk_st) return;
    CK(cudaSetDevice(p.cfg.dev0));
    CK(cudaDeviceSynchronize());
    unsigned long long s[LSK_NST];
    CK(cudaMemcpy(s, p.lsk_st, sizeof s, cudaMemcpyDeviceToHost));
    const double n = (double)s[0];
    if (!(n > 0)) return;
    auto gq = [&](double q) {
        double c = 0;
        for (int i = 0; i < 64; ++i) { c += (double)s[1 + i]; if (c >= q * n) return 0.25 * (i + 1); }
        return 16.0;
    };
    int gmax = 0;
    for (int i = 0; i < 64; ++i) if (s[1 + i]) gmax = i;
    printf("lm-head sketch probe: %.0f tokens; argmax coarse gap < p50 %.2f p99 %.2f p99.9 %.2f max %.2f%s; coarse rank", n,
           gq(0.5), gq(0.99), gq(0.999), 0.25 * (gmax + 1), gmax == 63 ? "+" : "");
    for (int i = 0; i < 20; ++i)
        if (s[65 + i]) printf(" %d:%llu", i == 0 ? 0 : 1 << (i - 1), s[65 + i]);
    printf("; rows within 2/4/6/8/10/12/16 mean");
    for (int i = 0; i < 7; ++i) printf(" %.0f", (double)s[85 + i] / n);
    printf(" max");
    for (int i = 0; i < 7; ++i) printf(" %llu", s[92 + i]);
    printf("; delta %.1f: %llu keys differ, %llu tokens\n", g_lsk_pd, s[99], s[100]);
}
void Engine::xstat_read(double* out) {
    const auto& p = *p_;
    unsigned long long a[4] = {0, 0, 0, 0}, b[4] = {0, 0, 0, 0};
    if (p.n_remote) {
        CK(cudaSetDevice(p.cfg.dev1));
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpyFromSymbol(b, d_xstat, sizeof(b)));
    }
    CK(cudaSetDevice(p.cfg.dev0));
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpyFromSymbol(a, d_xstat, sizeof(a)));
    out[0] = a[0] * 1e-9; out[1] = b[1] * 1e-9; out[2] = (double)b[2];
    out[3] = (double)p.trk_exp; out[4] = (double)p.trk_dense;
    const double head = p.dhead.d ? (double)p.dhead.row_bytes * p.draft_vocab : (double)p.output.row_bytes * p.draft_vocab;
    out[5] = p.trk_mtp_dense + NUSED * (p.trk_mtp_exp / (double)NEXP) + head;
    out[6] = p.n_layer - p.n_remote; out[7] = p.n_remote;
    out[8] = p.hg_gpu;
}
void Engine::spec_stats(double* out) const {
    const auto& p = *p_;
    out[0] = (double)p.spec_passes; out[1] = (double)p.spec_verified; out[2] = (double)p.spec_rows;
    out[3] = (double)p.spec_accepted;
}
void Engine::spec_hist(long long* out) const {
    memcpy(out, p_->spec_hist, sizeof(p_->spec_hist));
}
void Engine::read_residual(float* out) {
    CK(cudaSetDevice(p_->cfg.dev0));
    CK(cudaMemcpy(out, p_->res, HCD * 4, cudaMemcpyDeviceToHost));
}
void Engine::set_dump_layers(bool on) { p_->dump = on; }
void Engine::set_all_logits(bool on) { p_->all_logits = on; p_->all_logits_buf.clear(); }
const std::vector<float>& Engine::all_logits() const { return p_->all_logits_buf; }
void Engine::read_logits(float* out) {
    CK(cudaSetDevice(p_->cfg.dev0));
    CK(cudaMemcpy(out, p_->logits, (size_t)p_->n_vocab * 4, cudaMemcpyDeviceToHost));
}
void Engine::set_debug_layer(int il) { p_->dbg_layer = il; }
std::vector<std::pair<std::string, std::vector<float>>> Engine::get_taps() const { return p_->taps; }
void Engine::write_taps(const char* path) {
    FILE* f = fopen(path, "wb");
    for (auto& t : p_->taps) {
        int n = (int)t.first.size(); fwrite(&n, 4, 1, f); fwrite(t.first.data(), 1, n, f);
        int m = (int)t.second.size(); fwrite(&m, 4, 1, f); fwrite(t.second.data(), 4, m, f);
    }
    fclose(f);
}
void Engine::set_profile(bool on) { p_->prof = on; p_->prof_ms.clear(); p_->prof_steps = 0; p_->prof_vn.clear(); }
void Engine::print_profile() {
    auto& p = *p_;
    auto ntof = [](const std::string& l) {  // "v<NT> label" -> NT, else 0
        if (l.size() < 3 || l[0] != 'v' || l[1] < '0' || l[1] > '9') return 0;
        return atoi(l.c_str() + 1);
    };
    for (int nt = 0; nt <= NTV; ++nt) {
        const int n = nt ? (p.prof_vn.count(nt) ? p.prof_vn[nt] : 0) : p.prof_steps;
        if (!n) continue;
        double tot = 0;
        std::vector<std::pair<double, std::string>> v;
        for (auto& kv : p.prof_ms)
            if (ntof(kv.first) == nt) { tot += kv.second; v.push_back({kv.second, nt ? kv.first.substr(kv.first.find(' ') + 1) : kv.first}); }
        if (nt) fprintf(stderr, "profile of %d verify passes of %d tokens: %.3f ms/pass\n", n, nt, tot / n);
        else fprintf(stderr, "profile over %d steps: %.3f ms/step\n", n, tot / n);
        std::sort(v.rbegin(), v.rend());
        for (auto& x : v) fprintf(stderr, "  %-12s %8.3f ms/%s  %5.1f%%\n", x.second.c_str(), x.first / n, nt ? "pass" : "step", 100 * x.first / tot);
    }
}
const std::vector<float>& Engine::layer_dump() const { return p_->dumpbuf; }
