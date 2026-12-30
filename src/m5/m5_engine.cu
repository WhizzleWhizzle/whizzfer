// Mistral 5 Nano engine: weights, placement, CUDA graph of one step, expert workers.
//   dev0 (5070 Ti): all dense weights + LM head, states, KV cache, the experts of some MoE layers;
//   dev1 (3070):    the experts of some MoE layers, served through mapped-memory slots;
//   CPU threads:    the experts of the other MoE layers (pinned RAM), served through slots.
// The routed experts of a block read the residual streams before its mixer ("shortcut MoE"), so the CPU / dev1 work of
// a layer overlaps dev0's mixer and shared expert.
#include "m5_engine.h"
#include "m5_kernels.cuh"
#include "m5_prefill.cuh"
#include "m5_batch.cuh"
#include "m5_load.h"
#include <cuda_fp8.h>
#include <algorithm>
#include <atomic>
#include <functional>
#include <random>
#include <unordered_map>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>

namespace m5 {

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "m5: %s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); exit(1); } } while (0)

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

enum { MIX_GDP = 0, MIX_MQA = 1 };
enum { FFN_NONE = 0, FFN_DENSE = 1, FFN_MOE = 2 };
enum { EX_DEV0 = 0, EX_DEV1 = 1, EX_CPU = 2, EX_NONE = 3, EX_HOT = 4 };

struct Block {
    int mixer = 0, ffn = 0, moe = -1;
    std::string mp, fp;  // tensor prefixes of the mixer and the feed-forward
    float ar[3], aret[3], awr[3], fr[3], fret[3], fwr[3], sr[3];
    float *attn_norm = nullptr, *ffn_norm = nullptr, *sc_norm = nullptr;
    // GDP
    uint16_t *gdp_in = nullptr, *gdp_wo = nullptr;
    float *conv_w = nullptr, *A_log = nullptr, *dt_bias = nullptr, *o_norm = nullptr;
    // MQA
    uint8_t *qkv_w = nullptr, *qkv_s = nullptr, *wo_w = nullptr, *wo_s = nullptr;
    uint16_t* idx_wk = nullptr;
    float *idx_kn_w = nullptr, *idx_kn_b = nullptr;
    float *idx_qn_w = nullptr, *idx_qn_b = nullptr;
    uint8_t *idx_wqb_w = nullptr, *idx_wqb_s = nullptr;
    uint16_t* idx_wp = nullptr;
    // dense FFN
    uint8_t *f1_w = nullptr, *f1_s = nullptr, *f2_w = nullptr, *f2_s = nullptr;
    // MoE
    uint16_t *rl_w = nullptr, *up_w = nullptr;
    float *rbias = nullptr, *rnorm = nullptr;
    uint8_t *sh1_w = nullptr, *sh1_s = nullptr, *sh2_w = nullptr, *sh2_s = nullptr;
    int where = EX_NONE;
    uint8_t* ex = nullptr;
    uint8_t* ex_d0 = nullptr;   // RAM experts as GPU 0 addresses them (zero-copy)
    XSlot* slot = nullptr;
    // state
    float *S = nullptr, *conv = nullptr, *Kc = nullptr, *Vc = nullptr, *IKc = nullptr;
    uint8_t *Kc_q = nullptr, *Kc_s = nullptr, *Vc_q = nullptr, *Vc_s = nullptr, *IKc_q = nullptr, *IKc_s = nullptr;
    float *Ssh = nullptr, *convsh = nullptr;  // GDP state after the first token of a 2-token step (MTP rollback)
};

struct Mtp {  // the multi-token-prediction layer (one MQA + MoE block on its own residual) and the draft head
    float *ne = nullptr, *nh = nullptr, *attn_norm = nullptr, *ffn_norm = nullptr, *sc_norm = nullptr, *out_norm = nullptr;
    float *rbias = nullptr, *rnorm = nullptr, *idx_kn_w = nullptr, *idx_kn_b = nullptr;
    float *idx_qn_w = nullptr, *idx_qn_b = nullptr;
    uint8_t *lin_w = nullptr, *lin_s = nullptr, *qkv_w = nullptr, *qkv_s = nullptr, *wo_w = nullptr, *wo_s = nullptr;
    uint8_t *idx_wqb_w = nullptr, *idx_wqb_s = nullptr;
    uint8_t *sh1_w = nullptr, *sh1_s = nullptr, *sh2_w = nullptr, *sh2_s = nullptr;
    uint16_t *idx_wk = nullptr, *idx_wp = nullptr, *rl_w = nullptr, *up_w = nullptr;
    uint8_t* ex = nullptr;  // its 512 experts in VRAM
    float *Kc = nullptr, *Vc = nullptr, *IKc = nullptr;
    uint16_t *Kc_bf = nullptr, *Vc_bf = nullptr;
    uint8_t *IKc_q = nullptr, *IKc_s = nullptr;
    uint16_t* shead = nullptr;  // draft head: rows of output.weight for the token ids in sids
    std::vector<int> sids;
    int nsl = 0;
    float *xq = nullptr, *x = nullptr, *res = nullptr, *h = nullptr, *lg = nullptr, *prob = nullptr;
    int* am = nullptr;
};

struct Engine::Impl {
    Options o;
    SafeTensors st;
    std::vector<Block> B;
    float rd_f[3];
    float* final_norm = nullptr;
    uint16_t* head = nullptr;
    uint16_t* emb_host = nullptr;  // pinned, mapped
    // buffers (dev0)
    float *X, *xa, *xaq, *sc, *fin, *finq, *proj, *gy, *mixo, *qkv, *ikraw, *pm, *pl, *po, *attq, *rl, *rw, *latq, *hq,
        *part, *routed, *rup, *shh, *shout, *hfin, *logits;
    float *dsa_qn = nullptr, *dsa_iq = nullptr, *dsa_iw = nullptr, *dsa_scores = nullptr;
    int *dsa_sel = nullptr, *dsa_nsel = nullptr;
    int *rids, *amax;
    int maxch = 0;
    DParams* dp = nullptr;
    DParams* hp = nullptr;      // pinned
    int* hout = nullptr;        // pinned argmax
    int max_slots = 1;
    M5BatchParams* d_bp = nullptr;
    M5BatchParams* h_bp = nullptr;
    cudaStream_t s0 = nullptr, s1 = nullptr, s0b = nullptr;
    cudaEvent_t ev_fork[28], ev_join[28];
    float *hqz = nullptr, *partz = nullptr;
    uint8_t* zstage = nullptr;  // VRAM copies of the zero-copy experts' up parts
    int* zlids = nullptr;       // [t * TOPK + i] -> stage slot t * nzc + (i - i0), rebuilt with the graph
    cudaGraphExec_t g0 = nullptr, g_mtp_chain = nullptr;
    cudaGraphExec_t g0n[MAXT + 1] = {}, g1n[MAXT + 1] = {};  // step graphs by token count (1..MAXT); g0 = g0n[1]
    // dev1
    DParams *dp1 = nullptr, *dp1l = nullptr;
    int* rids1 = nullptr;
    float *rw1 = nullptr, *latq1 = nullptr, *hq1 = nullptr, *part1 = nullptr;
    XSlot* slots = nullptr;     // pinned, mapped, one per MoE layer (host pointer)
    XSlot *slots_d0 = nullptr, *slots_d1 = nullptr;  // the same, as each GPU addresses it
    std::vector<uint8_t*> cpu_ex;
    // hot mode
    uint8_t *pool0 = nullptr, *pool1 = nullptr;  // up parts of the hot experts, EX_UP each
    int *hot0 = nullptr, *hot1 = nullptr;        // [28][NEXP] pool slot on that GPU or -1
    std::vector<const uint8_t*> hup[28], hdn[28];
    std::vector<int8_t> hdev[28];
    int nhot0 = 0, nhot1 = 0;
    double hot_cov = 0;                          // calibration share of picks the GPUs hold
    Mtp M;
    bool mtp_on = false;
    std::unordered_map<const uint16_t*, C12> c12m;  // BF16 matrices (by their freed plain address) -> 12.25-bit form
    uint32_t step_no = 0;
    // dump
    float* dumpX = nullptr;     // [41][MAXT][3][DIM]
    int* dumpR = nullptr;       // [28][MAXT][TOPK]
    std::vector<float> lg_host;
    int has_dev1 = 0;
    unsigned long long* waitns = nullptr;  // per MoE layer, GPU 0 time spent waiting for the worker
    unsigned long long* stamps = nullptr;  // pinned mapped [28][4]: routed, zero-copy done, window done, combined
    unsigned long long* stamps_d = nullptr;
    unsigned long long *pst = nullptr, *pst_d = nullptr;  // profiling stamps [MAXT + 1][1024]
    std::vector<const char*> plab[MAXT + 1];
    std::vector<std::pair<std::string, double>> pacc[MAXT + 1];
    int pn[MAXT + 1] = {};
    double st_acc[28][4] = {};
    double st_up = 0;             // zc duration, window, join stall, wait after window
    int st_n = 0;

    // ---------------------------------------------------------------- loading helpers
    template <class T> T* dalloc(size_t n) { T* p; CK(cudaMalloc(&p, n * sizeof(T))); return p; }
    std::vector<uint16_t> rd_bf16(const std::string& n) {
        const STensor& t = st.get(n);
        if (t.dtype != "BF16") { fprintf(stderr, "m5: %s is %s, expected BF16\n", n.c_str(), t.dtype.c_str()); exit(1); }
        std::vector<uint16_t> v(t.nbytes / 2);
        st.read(t, v.data());
        return v;
    }
    std::vector<float> rd_f32(const std::string& n) {  // BF16 or F32 -> float
        const STensor& t = st.get(n);
        std::vector<float> v;
        if (t.dtype == "F32") { v.resize(t.nbytes / 4); st.read(t, v.data()); }
        else if (t.dtype == "BF16") {
            auto b = rd_bf16(n);
            v.resize(b.size());
            for (size_t i = 0; i < b.size(); i++) { uint32_t u = (uint32_t)b[i] << 16; memcpy(&v[i], &u, 4); }
        } else { fprintf(stderr, "m5: %s: unexpected dtype %s\n", n.c_str(), t.dtype.c_str()); exit(1); }
        return v;
    }
    float* up_f32(const std::string& n) {
        auto v = rd_f32(n);
        float* d = dalloc<float>(v.size());
        CK(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
        return d;
    }
    uint16_t* up_bf16_cat(const std::vector<std::string>& names, size_t* rows_out = nullptr) {
        size_t tot = 0;
        for (auto& n : names) tot += st.get(n).nbytes / 2;
        uint16_t* d = dalloc<uint16_t>(tot);
        size_t off = 0, rows = 0;
        for (auto& n : names) {
            auto v = rd_bf16(n);
            CK(cudaMemcpy(d + off, v.data(), v.size() * 2, cudaMemcpyHostToDevice));
            off += v.size();
            rows += st.get(n).shape[0];
        }
        if (rows_out) *rows_out = rows;
        return d;
    }
    // MXFP8 projection(s) stored as BF16 + qscale_weight: rounds w / qs to e4m3 (nearest even, clipped to +-448, as the
    // reference's mat(name, True)) and the power-of-two qs to E8M0; concatenates along rows.
    void up_fp8_cat(const std::vector<std::string>& names, uint8_t** w_out, uint8_t** s_out) {
        size_t tw = 0, ts = 0;
        for (auto& n : names) { const STensor& t = st.get(n + ".weight"); tw += t.nbytes / 2; ts += t.nbytes / 2 / 32; }
        uint8_t* dw = dalloc<uint8_t>(tw);
        uint8_t* ds = dalloc<uint8_t>(ts);
        size_t ow = 0, os = 0;
        for (auto& n : names) {
            auto w = rd_bf16(n + ".weight");
            auto q = rd_f32(n + ".qscale_weight");
            const STensor& t = st.get(n + ".weight");
            const int64_t R = t.shape[0], K = t.shape[1];
            if ((int64_t)q.size() != R * K / 32) { fprintf(stderr, "m5: %s: qscale shape mismatch\n", n.c_str()); exit(1); }
            std::vector<uint8_t> cw(R * K), cs(R * K / 32);
            for (int64_t i = 0; i < R * K / 32; i++) {
                uint32_t qb;
                memcpy(&qb, &q[i], 4);
                const uint32_t ex = (qb >> 23) & 0xFF;
                if ((qb & 0x807FFFFFu) != 0 || ex == 0 || ex == 255) {
                    fprintf(stderr, "m5: %s: qscale %g is not a positive normal power of two\n", n.c_str(), q[i]);
                    exit(1);
                }
                cs[i] = (uint8_t)ex;
                const float qs = q[i];
                for (int j = 0; j < 32; j++) {
                    uint32_t u = (uint32_t)w[i * 32 + j] << 16;
                    float f;
                    memcpy(&f, &u, 4);
                    float v = f / qs;
                    v = fminf(fmaxf(v, -448.f), 448.f);
                    cw[i * 32 + j] = (uint8_t)__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
                }
            }
            CK(cudaMemcpy(dw + ow, cw.data(), cw.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(ds + os, cs.data(), cs.size(), cudaMemcpyHostToDevice));
            ow += cw.size();
            os += cs.size();
        }
        *w_out = dw;
        *s_out = ds;
    }
    static float sigm(float x) { return 1.f / (1.f + expf(-x)); }
    void reader(const std::string& n, float* f) {
        auto v = rd_f32(n);
        for (int s = 0; s < 3; s++) f[s] = sigm(v[s]);
    }
    void writer(const std::string& pre, float* ret, float* wr) {
        auto r = rd_f32(pre + "writer.discount.retention_logit");
        auto w = rd_f32(pre + "writer.write_logit");
        for (int s = 0; s < 3; s++) {
            ret[s] = 1.f - 0.1f * sigm(-r[s]);
            wr[s] = 2.f * sigm(w[s]);
        }
    }

    // expert repack: checkpoint (w1, s1, w2 [768][2048], s2 [768][128]) -> engine layout (m5_cpu.h)
    void load_expert(const std::string& pre, uint8_t* dst, std::vector<uint8_t>& tmp) {
        st.read(pre + "w1.weight", dst);
        st.read(pre + "w1.weight_scale", dst + EX_W1);
        {  // s1 [4096][24] -> grouped by 4 rows [1024][24][4] (one 32-bit load per 4 rows on the GPU, a vector on the CPU)
            uint8_t* s1 = dst + EX_W1;
            tmp.assign(s1, s1 + EX_S1);
            for (int r = 0; r < HID; r++)
                for (int b = 0; b < LAT / 32; b++) s1[((size_t)(r >> 2) * (LAT / 32) + b) * 4 + (r & 3)] = tmp[(size_t)r * (LAT / 32) + b];
        }
        tmp.resize(EX_W2 + EX_S2);
        st.read(pre + "w2.weight", tmp.data());
        st.read(pre + "w2.weight_scale", tmp.data() + EX_W2);
        uint8_t* w2t = dst + EX_W1 + EX_S1;
        const uint8_t* w2 = tmp.data();
        for (int o = 0; o < LAT; o += 2) {
            const uint8_t* ra = w2 + (size_t)o * (HID / 2);
            const uint8_t* rb = ra + HID / 2;
            for (int j = 0; j < HID / 2; j++) {
                const uint8_t a = ra[j], b = rb[j];
                w2t[(size_t)(2 * j) * (LAT / 2) + o / 2] = (uint8_t)((a & 15) | ((b & 15) << 4));
                w2t[(size_t)(2 * j + 1) * (LAT / 2) + o / 2] = (uint8_t)((a >> 4) | (b & 0xF0));
            }
        }
        uint8_t* s2t = w2t + EX_W2;
        const uint8_t* s2 = tmp.data() + EX_W2;
        for (int o = 0; o < LAT; o++)
            for (int b = 0; b < HID / 32; b++) s2t[(size_t)b * LAT + o] = s2[(size_t)o * (HID / 32) + b];
    }
    void load_layer_experts(const std::string& fp, uint8_t* dst, int threads) {
        std::atomic<int> next{0};
        std::vector<std::thread> th;
        for (int i = 0; i < threads; i++)
            th.emplace_back([&] {
                std::vector<uint8_t> tmp;
                for (int e; (e = next.fetch_add(1)) < NEXP;)
                    load_expert(fp + "experts." + std::to_string(e) + ".", dst + (size_t)e * EX_BYTES, tmp);
            });
        for (auto& t : th) t.join();
    }

    bool load(const Options& opt, std::string* err) {
        o = opt;
        const double t0 = now_s();
        if (!st.open(o.model_dir, err)) return false;
        const std::string params = read_text_file(o.model_dir + "/params.json");
        const size_t pk = params.find("\"hybrid_layer_pattern\"");
        if (pk == std::string::npos) { *err = "params.json: no hybrid_layer_pattern"; return false; }
        const size_t q0 = params.find('"', params.find(':', pk) + 1), q1 = params.find('"', q0 + 1);
        const std::string pat = params.substr(q0 + 1, q1 - q0 - 1);
        // blocks (as the reference's Model._blocks)
        for (size_t i = 0; i < pat.size(); i++) {
            const char ch = pat[i];
            const std::string own = "layers." + std::to_string(i) + ".";
            if (ch == 'M' || ch == '*') {
                Block b;
                b.mixer = ch == 'M' ? MIX_GDP : MIX_MQA;
                b.mp = own;
                B.push_back(b);
            } else {
                Block& b = B.back();
                b.fp = st.has(own + "ffn_norm.weight") ? own : b.mp;
                b.ffn = ch == '-' ? FFN_DENSE : FFN_MOE;
            }
        }
        int nmoe = 0;
        for (auto& b : B) if (b.ffn == FFN_MOE) b.moe = nmoe++;
        if (B.size() != 40 || nmoe != 28) { *err = "unexpected layer pattern " + pat; return false; }

        CK(cudaSetDeviceFlags(cudaDeviceMapHost | cudaDeviceScheduleBlockingSync));
        int ndev = 0;
        CK(cudaGetDeviceCount(&ndev));
        has_dev1 = ndev > 1 && o.dev1_layers != 0;
        if (has_dev1) { CK(cudaSetDevice(1)); CK(cudaSetDeviceFlags(cudaDeviceMapHost | cudaDeviceScheduleBlockingSync)); }
        CK(cudaSetDevice(0));

        // ---------------- dense weights on dev0
        for (auto& b : B) {
            const std::string& m = b.mp;
            reader(m + "attention_connection.reader.read_logit", b.ar);
            writer(m + "attention_connection.", b.aret, b.awr);
            b.attn_norm = up_f32(m + "attention_norm.weight");
            if (b.mixer == MIX_GDP) {
                size_t rows;
                b.gdp_in = up_bf16_cat({m + "attention.wq.weight", m + "attention.wk.weight", m + "attention.wv.weight",
                                        m + "attention.wo_gate.weight", m + "attention.w_decay.weight", m + "attention.w_beta.weight"}, &rows);
                if (rows != GPROJ) { *err = "GDP projection rows"; return false; }
                b.gdp_wo = up_bf16_cat({m + "attention.wo.weight"});
                std::vector<float> cw;
                for (const char* n : {"q", "k", "v"}) { auto v = rd_f32(m + "attention." + n + "_conv1d.weight"); cw.insert(cw.end(), v.begin(), v.end()); }
                if (cw.size() != (size_t)GCONV * 4) { *err = "conv weights"; return false; }
                b.conv_w = dalloc<float>(cw.size());
                CK(cudaMemcpy(b.conv_w, cw.data(), cw.size() * 4, cudaMemcpyHostToDevice));
                b.A_log = up_f32(m + "attention.decay.A_log");
                b.dt_bias = up_f32(m + "attention.decay.dt_bias");
                b.o_norm = up_f32(m + "attention.o_norm.weight");
            } else {
                up_fp8_cat({m + "attention.wq", m + "attention.wk", m + "attention.wv"}, &b.qkv_w, &b.qkv_s);
                up_fp8_cat({m + "attention.wo"}, &b.wo_w, &b.wo_s);
                b.idx_wk = up_bf16_cat({m + "attention.indexer.wk.weight"});
                b.idx_kn_w = up_f32(m + "attention.indexer.k_norm.weight");
                b.idx_kn_b = up_f32(m + "attention.indexer.k_norm.bias");
                b.idx_qn_w = up_f32(m + "attention.indexer.q_input_norm.weight");
                b.idx_qn_b = up_f32(m + "attention.indexer.q_input_norm.bias");
                up_fp8_cat({m + "attention.indexer.wq_b"}, &b.idx_wqb_w, &b.idx_wqb_s);
                b.idx_wp = up_bf16_cat({m + "attention.indexer.weights_proj.weight"});
            }
            if (b.ffn != FFN_NONE) {
                const std::string& f = b.fp;
                reader(f + "ffn_connection.reader.read_logit", b.fr);
                writer(f + "ffn_connection.", b.fret, b.fwr);
                b.ffn_norm = up_f32(f + "ffn_norm.weight");
            }
            if (b.ffn == FFN_DENSE) {
                up_fp8_cat({b.fp + "ffn.ffn.w1"}, &b.f1_w, &b.f1_s);
                up_fp8_cat({b.fp + "ffn.ffn.w2"}, &b.f2_w, &b.f2_s);
            } else if (b.ffn == FFN_MOE) {
                const std::string& f = b.fp;
                reader(f + "shortcut_moe_reader.read_logit", b.sr);
                b.sc_norm = up_f32(f + "shortcut_moe_pre_norm.weight");
                b.rl_w = up_bf16_cat({f + "gate.weight", f + "routed_expert_down_proj.weight"});
                b.rbias = up_f32(f + "router_biases");
                b.rnorm = up_f32(f + "routed_expert_norm.weight");
                b.up_w = up_bf16_cat({f + "routed_expert_up_proj.weight"});
                up_fp8_cat({f + "shared_experts.w1"}, &b.sh1_w, &b.sh1_s);
                up_fp8_cat({f + "shared_experts.w2"}, &b.sh2_w, &b.sh2_s);
            }
        }
        reader("wide_residual_readout.read_logit", rd_f);
        final_norm = up_f32("norm.weight");
        head = up_bf16_cat({"output.weight"});
        if (o.verbose) fprintf(stderr, "m5: dense weights on GPU 0 in %.1f s\n", now_s() - t0);

        // ---------------- embedding in pinned mapped RAM
        {
            const STensor& t = st.get("tok_embeddings.weight");
            CK(cudaHostAlloc((void**)&emb_host, t.nbytes, cudaHostAllocMapped | cudaHostAllocPortable));
            const int nth = 8;
            std::vector<std::thread> th;
            for (int i = 0; i < nth; i++)
                th.emplace_back([&, i] {
                    const uint64_t a = t.nbytes * i / nth & ~4095ull, b2 = i == nth - 1 ? t.nbytes : t.nbytes * (i + 1) / nth & ~4095ull;
                    st.read(t, (uint8_t*)emb_host + a, a, b2 - a);
                });
            for (auto& x : th) x.join();
        }

        // ---------------- states and buffers on dev0
        max_slots = std::max(1, std::min(M5_MAX_BATCH, o.max_slots));
        if (const char* env_d = getenv("WHIZZFER_M5_DENSE")) {
            if (env_d[0] && env_d[0] != '0') o.dense_attn = 1;
        }
        maxch = o.quant ? DSA_CH : (o.max_ctx + ACH - 1) / ACH;
        for (auto& b : B) {
            if (b.mixer == MIX_GDP) {
                b.S = dalloc<float>((size_t)max_slots * GH * GV * GK);
                b.conv = dalloc<float>((size_t)max_slots * 3 * GCONV);
                b.Ssh = dalloc<float>((size_t)(MAXT - 1) * GH * GV * GK);
                b.convsh = dalloc<float>((size_t)(MAXT - 1) * 3 * GCONV);
                CK(cudaMemset(b.S, 0, (size_t)max_slots * GH * GV * GK * 4));
                CK(cudaMemset(b.conv, 0, (size_t)max_slots * 3 * GCONV * 4));
            } else if (o.quant) {
                b.Kc_q = dalloc<uint8_t>((size_t)max_slots * o.max_ctx * HD);
                b.Kc_s = dalloc<uint8_t>((size_t)max_slots * o.max_ctx * 2);
                b.Vc_q = dalloc<uint8_t>((size_t)max_slots * o.max_ctx * HD);
                b.Vc_s = dalloc<uint8_t>((size_t)max_slots * o.max_ctx * 2);
                b.IKc_q = dalloc<uint8_t>((size_t)max_slots * o.max_ctx * IDXD);
                b.IKc_s = dalloc<uint8_t>((size_t)max_slots * o.max_ctx);
            } else {
                b.Kc = dalloc<float>((size_t)max_slots * o.max_ctx * HD);
                b.Vc = dalloc<float>((size_t)max_slots * o.max_ctx * HD);
                b.IKc = dalloc<float>((size_t)max_slots * o.max_ctx * IDXD);
            }
        }
        d_bp = dalloc<M5BatchParams>(1);
        CK(cudaHostAlloc((void**)&h_bp, sizeof(M5BatchParams), cudaHostAllocPortable));
        memset(h_bp, 0, sizeof(M5BatchParams));
        if (o.quant) {
            dsa_qn = dalloc<float>(MAXT * DIM);
            CK(cudaMemset(dsa_qn, 0, (size_t)MAXT * DIM * 4));
            dsa_iq = dalloc<float>(MAXT * DSA_NH * IDXD);
            dsa_iw = dalloc<float>(MAXT * DSA_NH);
            dsa_scores = dalloc<float>((size_t)MAXT * o.max_ctx);
            dsa_sel = dalloc<int>(MAXT * DSA_TOPK);
            dsa_nsel = dalloc<int>(MAXT);
        }
        X = dalloc<float>((size_t)MAXT * 3 * DIM);
        xa = dalloc<float>(MAXT * DIM); xaq = dalloc<float>(MAXT * DIM); sc = dalloc<float>(MAXT * DIM);
        fin = dalloc<float>(MAXT * DIM); finq = dalloc<float>(MAXT * DIM);
        proj = dalloc<float>((size_t)MAXT * GPROJ); gy = dalloc<float>(MAXT * GGATE); mixo = dalloc<float>(MAXT * DIM);
        qkv = dalloc<float>(MAXT * QKV); ikraw = dalloc<float>(MAXT * IDXD);
        pm = dalloc<float>((size_t)MAXT * maxch * NQH); pl = dalloc<float>((size_t)MAXT * maxch * NQH);
        po = dalloc<float>((size_t)MAXT * maxch * NQH * HD); attq = dalloc<float>(MAXT * NQH * HD);
        rl = dalloc<float>(MAXT * 1280); rw = dalloc<float>(MAXT * TOPK); rids = dalloc<int>(MAXT * TOPK);
        latq = dalloc<float>(MAXT * LAT); hq = dalloc<float>((size_t)MAXT * TOPK * HID);
        part = dalloc<float>((size_t)MAXT * TOPK * NG2 * LAT); routed = dalloc<float>(MAXT * LAT);
        rup = dalloc<float>(MAXT * DIM); shh = dalloc<float>((size_t)MAXT * FHID); shout = dalloc<float>(MAXT * DIM);
        hfin = dalloc<float>(MAXT * DIM); logits = dalloc<float>((size_t)MAXT * VOCAB); amax = dalloc<int>(MAXT);
        CK(cudaMemset(routed, 0, MAXT * LAT * 4));
        dp = dalloc<DParams>(1);
        waitns = dalloc<unsigned long long>(28);
        if (o.stamps) {
            CK(cudaHostAlloc((void**)&stamps, 28 * 8 * 8, cudaHostAllocMapped | cudaHostAllocPortable));
            CK(cudaHostGetDevicePointer((void**)&stamps_d, stamps, 0));
        }
        CK(cudaMemset(waitns, 0, 28 * 8));
        if (o.prof) {
            CK(cudaHostAlloc((void**)&pst, (MAXT + 1) * 1024 * 8, cudaHostAllocMapped | cudaHostAllocPortable));
            CK(cudaHostGetDevicePointer((void**)&pst_d, pst, 0));
        }
        CK(cudaHostAlloc((void**)&hp, sizeof(DParams), cudaHostAllocPortable | cudaHostAllocMapped));
        CK(cudaHostAlloc((void**)&hout, 128, cudaHostAllocPortable));
        memset(hp, 0, sizeof(DParams));
        CK(cudaHostAlloc((void**)&slots, sizeof(XSlot) * 28, cudaHostAllocPortable | cudaHostAllocMapped));
        memset((void*)slots, 0, sizeof(XSlot) * 28);
        CK(cudaHostGetDevicePointer((void**)&slots_d0, (void*)slots, 0));
        if (has_dev1) { CK(cudaSetDevice(1)); CK(cudaHostGetDevicePointer((void**)&slots_d1, (void*)slots, 0)); CK(cudaSetDevice(0)); }
        if (o.dump) dumpX = dalloc<float>((size_t)41 * MAXT * 3 * DIM);
        if (o.dump || o.routes) dumpR = dalloc<int>(28 * MAXT * TOPK);

        if (o.mtp && st.has("mtp_linear.weight") && !load_mtp(err)) return false;
        if (o.c12 && !compress_bf16(err)) return false;
        if (o.hot && !o.no_experts) {
            if (!load_hot(has_dev1, err)) return false;
            goto experts_done;
        }
        {
        // ---------------- expert placement
        // attention blocks' MoE first on the GPUs (their mixer is short, little time to hide a CPU layer behind)
        std::vector<int> order;
        for (auto& b : B) if (b.ffn == FFN_MOE && b.mixer == MIX_MQA) order.push_back(&b - &B[0]);
        for (auto& b : B) if (b.ffn == FFN_MOE && b.mixer == MIX_GDP) order.push_back(&b - &B[0]);
        size_t fr0, tot0;
        CK(cudaMemGetInfo(&fr0, &tot0));
        const size_t LBYTES = (size_t)NEXP * EX_BYTES;
        int n0 = (int)((fr0 > (1200ull << 20) ? fr0 - (1200ull << 20) : 0) / LBYTES);
        if (o.dev0_layers >= 0) n0 = o.dev0_layers < n0 ? o.dev0_layers : n0;
        int n1 = 0;
        size_t fr1 = 0, tot1 = 0;
        if (has_dev1) {
            CK(cudaSetDevice(1));
            CK(cudaMemGetInfo(&fr1, &tot1));
            n1 = (int)((fr1 > (400ull << 20) ? fr1 - (400ull << 20) : 0) / LBYTES);
            if (o.dev1_layers >= 0) n1 = o.dev1_layers < n1 ? o.dev1_layers : n1;
            CK(cudaSetDevice(0));
        }
        if (o.no_experts) n0 = n1 = 0;
        if (n0 > 28) n0 = 28;
        if (n0 + n1 > 28) n1 = 28 - n0;
        for (size_t i = 0; i < order.size(); i++) {
            Block& b = B[order[i]];
            b.where = o.no_experts ? EX_NONE : i < (size_t)n0 ? EX_DEV0 : i < (size_t)(n0 + n1) ? EX_DEV1 : EX_CPU;
            b.slot = slots + b.moe;
        }
        if (o.verbose)
            fprintf(stderr, "m5: experts: %d layers on GPU 0 (%.1f GB free), %d on GPU 1 (%.1f GB free), %d in RAM\n", n0,
                    fr0 / 1e9, n1, fr1 / 1e9, o.no_experts ? 0 : 28 - n0 - n1);
        uint8_t* stage = nullptr;
        if (n0 + n1 > 0) CK(cudaHostAlloc((void**)&stage, LBYTES, cudaHostAllocPortable));
        const double t1 = now_s();
        size_t loaded = 0;
        for (int i : order) {
            Block& b = B[i];
            if (b.where == EX_NONE) continue;
            if (b.where == EX_CPU) {
                uint8_t* h;
                if (cudaHostAlloc((void**)&h, LBYTES, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
                    *err = "cannot pin RAM for the experts of layer " + b.fp;
                    return false;
                }
                load_layer_experts(b.fp, h, 16);
                b.ex = h;
                CK(cudaHostGetDevicePointer((void**)&b.ex_d0, h, 0));
                cpu_ex.push_back(h);
            } else {
                load_layer_experts(b.fp, stage, 16);
                CK(cudaSetDevice(b.where == EX_DEV0 ? 0 : 1));
                CK(cudaMalloc(&b.ex, LBYTES));
                CK(cudaMemcpy(b.ex, stage, LBYTES, cudaMemcpyHostToDevice));
                CK(cudaSetDevice(0));
            }
            loaded += LBYTES;
            if (o.verbose) fprintf(stderr, "\rm5: experts %5.1f GB (%.1f GB/s)   ", loaded / 1e9, loaded / 1e9 / (now_s() - t1));
        }
        if (o.verbose) fprintf(stderr, "\n");
        if (stage) cudaFreeHost(stage);
        }
    experts_done:

        // ---------------- dev1 buffers
        if (has_dev1 && (o.hot ? nhot1 > 0 : any_dev1())) {
            CK(cudaSetDevice(1));
            dp1 = dalloc<DParams>(1); dp1l = dalloc<DParams>(1);
            rids1 = dalloc<int>(MAXT * TOPK); rw1 = dalloc<float>(MAXT * TOPK); latq1 = dalloc<float>(MAXT * LAT);
            hq1 = dalloc<float>((size_t)MAXT * TOPK * HID); part1 = dalloc<float>((size_t)MAXT * TOPK * NG2 * LAT);
            CK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));
            CK(cudaSetDevice(0));
        }
        CK(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking));
        { int lo, hi; CK(cudaDeviceGetStreamPriorityRange(&lo, &hi)); CK(cudaStreamCreateWithPriority(&s0b, cudaStreamNonBlocking, hi)); }
        for (int i = 0; i < 28; i++) {
            CK(cudaEventCreateWithFlags(&ev_fork[i], cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&ev_join[i], cudaEventDisableTiming));
        }
        if (!o.hot) {  // zero-copy experts (whole-layer mode)
            hqz = dalloc<float>((size_t)MAXT * TOPK * HID);
            zstage = dalloc<uint8_t>((size_t)MAXT * TOPK * EX_BYTES);
            zlids = dalloc<int>(MAXT * TOPK);
            partz = dalloc<float>((size_t)MAXT * TOPK * NG2 * LAT);
        }

        // ---------------- CPU expert service
        std::vector<CpuLayer> cl;
        for (auto& b : B)
            if (b.where == EX_CPU) cl.push_back({b.ex, b.slot});
            else if (b.where == EX_HOT) {
                CpuLayer L;
                L.experts = nullptr;
                L.slot = b.slot;
                L.up = hup[b.moe].data();
                L.dn = hdn[b.moe].data();
                L.dev = hdev[b.moe].data();
                cl.push_back(L);
            }
        if (!cl.empty()) cpu_start(cl.data(), (int)cl.size(), o.cpu_threads, o.quant);

        build_graphs();
        if (o.prefill) pf_alloc();
        if (o.verbose) fprintf(stderr, "m5: loaded in %.1f s\n", now_s() - t0);
        return true;
    }

    bool load_mtp(std::string* err) {
        const double t0 = now_s();
        const std::string m = "mtp_layers.0.";
        M.ne = up_f32("mtp_norm_e.weight");
        M.nh = up_f32("mtp_norm_h.weight");
        M.out_norm = up_f32("mtp_norm.weight");
        up_fp8_cat({"mtp_linear"}, &M.lin_w, &M.lin_s);
        M.attn_norm = up_f32(m + "attention_norm.weight");
        up_fp8_cat({m + "attention.wq", m + "attention.wk", m + "attention.wv"}, &M.qkv_w, &M.qkv_s);
        up_fp8_cat({m + "attention.wo"}, &M.wo_w, &M.wo_s);
        M.idx_wk = up_bf16_cat({m + "attention.indexer.wk.weight"});
        M.idx_kn_w = up_f32(m + "attention.indexer.k_norm.weight");
        M.idx_kn_b = up_f32(m + "attention.indexer.k_norm.bias");
        M.idx_qn_w = up_f32(m + "attention.indexer.q_input_norm.weight");
        M.idx_qn_b = up_f32(m + "attention.indexer.q_input_norm.bias");
        up_fp8_cat({m + "attention.indexer.wq_b"}, &M.idx_wqb_w, &M.idx_wqb_s);
        M.idx_wp = up_bf16_cat({m + "attention.indexer.weights_proj.weight"});
        M.ffn_norm = up_f32(m + "ffn_norm.weight");
        M.sc_norm = up_f32(m + "shortcut_moe_pre_norm.weight");
        M.rl_w = up_bf16_cat({m + "gate.weight", m + "routed_expert_down_proj.weight"});
        M.rbias = up_f32(m + "router_biases");
        M.rnorm = up_f32(m + "routed_expert_norm.weight");
        M.up_w = up_bf16_cat({m + "routed_expert_up_proj.weight"});
        up_fp8_cat({m + "shared_experts.w1"}, &M.sh1_w, &M.sh1_s);
        up_fp8_cat({m + "shared_experts.w2"}, &M.sh2_w, &M.sh2_s);
        {
            std::vector<uint8_t> h((size_t)NEXP * EX_BYTES);
            load_layer_experts(m, h.data(), 16);
            CK(cudaMalloc(&M.ex, h.size()));
            CK(cudaMemcpy(M.ex, h.data(), h.size(), cudaMemcpyHostToDevice));
        }
        if (o.quant) {
            M.Kc_bf = dalloc<uint16_t>((size_t)o.max_ctx * HD);
            M.Vc_bf = dalloc<uint16_t>((size_t)o.max_ctx * HD);
            M.IKc_q = dalloc<uint8_t>((size_t)o.max_ctx * IDXD);
            M.IKc_s = dalloc<uint8_t>((size_t)o.max_ctx);
        } else {
            M.Kc = dalloc<float>((size_t)o.max_ctx * HD);
            M.Vc = dalloc<float>((size_t)o.max_ctx * HD);
            M.IKc = dalloc<float>((size_t)o.max_ctx * IDXD);
        }
        // draft head: the listed (most frequent) tokens first, then the lowest ids
        M.nsl = std::max(1, std::min(o.draft_vocab, VOCAB));
        std::vector<char> in(VOCAB, 0);
        if (!o.draft_file.empty())
            if (FILE* f = fopen(o.draft_file.c_str(), "rb")) {
                int v;
                while ((int)M.sids.size() < M.nsl && fread(&v, 4, 1, f) == 1)
                    if (v >= 0 && v < VOCAB && !in[v]) { in[v] = 1; M.sids.push_back(v); }
                fclose(f);
            }
        const size_t listed = M.sids.size();
        for (int v = 0; (int)M.sids.size() < M.nsl; v++) if (!in[v]) M.sids.push_back(v);
        std::sort(M.sids.begin(), M.sids.end());
        int* ids_d = dalloc<int>(M.nsl);
        CK(cudaMemcpy(ids_d, M.sids.data(), M.nsl * 4, cudaMemcpyHostToDevice));
        M.shead = dalloc<uint16_t>((size_t)M.nsl * DIM);
        k_gather_rows<<<M.nsl, 128>>>(head, ids_d, M.nsl, M.shead);
        CK(cudaDeviceSynchronize());
        CK(cudaFree(ids_d));
        M.xq = dalloc<float>((size_t)MAXT * 2 * DIM);
        M.x = dalloc<float>(MAXT * DIM);
        M.res = dalloc<float>(MAXT * DIM);
        M.h = dalloc<float>(MAXT * DIM);
        M.lg = dalloc<float>((size_t)MAXT * M.nsl);
        M.am = dalloc<int>(MAXT);
        M.prob = dalloc<float>(MAXT);
        mtp_on = true;
        if (o.verbose) fprintf(stderr, "m5: MTP layer and its 512 experts on GPU 0 in %.1f s; draft head %d tokens (%zu listed)\n",
                               now_s() - t0, M.nsl, listed);
        return true;
    }

    template <int NT>
    void record_mtp(cudaStream_t s, const uint16_t* embd, const float* h_src, const int* amax_ptr,
                    const std::function<void(const char*)>& P) {
        Mtp& m = M;
        k_mtp_in<<<MAXT, 1024, 0, s>>>(embd, amax_ptr, h_src, m.ne, m.nh, m.xq, o.quant, dp);
        gemv_fp8<NT, 0>(s, m.lin_w, m.lin_s, DIM, 2 * DIM, m.xq, m.x, DIM);
        P("mtp: input");
        k_rmsq<<<MAXT, 1024, 0, s>>>(m.x, nullptr, nullptr, nullptr, m.attn_norm, xa, xaq, o.quant, dp);
        k_rmsq<<<MAXT, 1024, 0, s>>>(m.x, nullptr, nullptr, nullptr, m.sc_norm, sc, nullptr, o.quant, dp);
        gemv_fp8<NT, 0>(s, m.qkv_w, m.qkv_s, QKV, DIM, xaq, qkv, QKV);
        gemv_bf16<NT>(s, m.idx_wk, IDXD, DIM, xa, ikraw, IDXD);
        if (o.quant) {
            k_mqa_prep_bf16<<<MAXT, 256, 0, s>>>(qkv, ikraw, m.idx_kn_w, m.idx_kn_b, m.Kc_bf, m.Vc_bf, m.IKc_q, m.IKc_s, dp);
            if (!o.dense_attn) {
                k_dsa_qprep<<<NT, 1024, 0, s>>>(xa, m.idx_qn_w, m.idx_qn_b, m.idx_wp, dsa_qn, dsa_iw, DSA_TOPK, dp);
                gemv_fp8<NT, 0>(s, m.idx_wqb_w, m.idx_wqb_s, DSA_NH * IDXD, DIM, dsa_qn, dsa_iq, DSA_NH * IDXD, DSA_TOPK);
                k_dsa_qfp8<<<dim3(DSA_NH, NT), 32, 0, s>>>(dsa_iq, DSA_TOPK, dp);
                k_dsa_score<NT><<<(o.max_ctx + 31) / 32, 256, 0, s>>>(dsa_iq, dsa_iw, m.IKc_q, m.IKc_s, dsa_scores, o.max_ctx, DSA_TOPK, dp);
                k_dsa_topk<<<NT, 1024, 0, s>>>(dsa_scores, dsa_sel, dsa_nsel, o.max_ctx, DSA_TOPK, dp);
            }
            k_mqa_attn_bf16<<<dim3(DSA_CH, NT), 256, 0, s>>>(qkv, m.Kc_bf, m.Vc_bf, dsa_sel, o.dense_attn ? nullptr : dsa_nsel, pm, pl, po, dp);
            k_mqa_combine<<<NT, 256, 0, s>>>(pm, pl, po, attq, DSA_CH, o.quant, dp);
        } else {
            k_mqa_prep<<<MAXT, 256, 0, s>>>(qkv, ikraw, m.idx_kn_w, m.idx_kn_b, m.Kc, m.Vc, m.IKc, 0, dp);
            k_mqa_attn<<<dim3(maxch, MAXT), 256, 0, s>>>(qkv, m.Kc, m.Vc, pm, pl, po, maxch, dp);
            k_mqa_combine<<<MAXT, 256, 0, s>>>(pm, pl, po, attq, maxch, o.quant, dp);
        }
        gemv_fp8<NT, 0>(s, m.wo_w, m.wo_s, DIM, NQH * HD, attq, mixo, DIM);
        P("mtp: attention");
        k_rmsq<<<MAXT, 1024, 0, s>>>(m.x, mixo, nullptr, m.res, m.ffn_norm, fin, finq, o.quant, dp);
        gemv_bf16<NT>(s, m.rl_w, 1280, DIM, sc, rl, 1280);
        k_route<<<NT, 512, 0, s>>>(rl, m.rbias, 3.16f, rids, rw, latq, nullptr, TOPK, o.quant, dp);
        k_exp_up<<<dim3(MAXT * TOPK, HID / 32), 256, 0, s>>>(m.ex, rids, latq, hq, o.quant, dp, 0, TOPK);
        k_exp_down<<<dim3(MAXT * TOPK, NG2), 96, 0, s>>>(m.ex, rids, hq, part, dp, 0, TOPK);
        k_exp_reduce<<<1, 768, 0, s>>>(part, rw, routed, nullptr, dp);
        P("mtp: router + experts");
        gemv_fp8<NT, 1>(s, m.sh1_w, m.sh1_s, SHID, DIM, finq, shh, SHID);
        gemv_fp8<NT, 0>(s, m.sh2_w, m.sh2_s, DIM, SHID, shh, shout, DIM);
        gemv_bf16<NT>(s, m.up_w, DIM, LAT, routed, rup, DIM, m.rnorm);
        P("mtp: shared expert + latent up");
        k_rmsq<<<MAXT, 1024, 0, s>>>(rup, shout, m.res, nullptr, m.out_norm, m.h, nullptr, o.quant, dp);
        gemv_bf16<NT>(s, m.shead, m.nsl, DIM, m.h, m.lg, m.nsl);
        k_argmax<<<MAXT, 1024, 0, s>>>(m.lg, m.nsl, m.am, dp, m.prob);
        P("mtp: draft head");
        CK(cudaMemcpyAsync(hout + MAXT, m.am, MAXT * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(hout + 2 * MAXT, m.prob, MAXT * 4, cudaMemcpyDeviceToHost, s));
    }

    // Re-encode the BF16 GEMV matrices in 12.25 bits on the GPU; each is checked against the BF16 kernel (bitwise, 1 and
    // 2 tokens) before its BF16 copy is freed.
    bool compress_bf16(std::string* err) {
        const double t0 = now_s();
        struct Item { uint16_t* w; int rows, K; };
        std::vector<Item> L;
        for (auto& b : B) {
            if (b.gdp_in) L.push_back({b.gdp_in, GPROJ, DIM});
            if (b.gdp_wo) L.push_back({b.gdp_wo, DIM, GGATE});
            if (b.idx_wk) L.push_back({b.idx_wk, IDXD, DIM});
            if (b.rl_w) L.push_back({b.rl_w, 1280, DIM});
            if (b.up_w) L.push_back({b.up_w, DIM, LAT});
        }
        L.push_back({head, VOCAB, DIM});
        if (mtp_on) {
            L.push_back({M.idx_wk, IDXD, DIM});
            L.push_back({M.rl_w, 1280, DIM});
            L.push_back({M.up_w, DIM, LAT});
            L.push_back({M.shead, M.nsl, DIM});
        }
        unsigned* cnt = dalloc<unsigned>(1);
        {  // test input: 2 tokens of normal values
            std::vector<float> xh(2 * DIM);
            std::mt19937 rng(7);
            std::normal_distribution<float> nd;
            for (auto& v : xh) v = nd(rng);
            CK(cudaMemcpy(xa, xh.data(), xh.size() * 4, cudaMemcpyHostToDevice));
            DParams d{};
            d.ntok = 2;
            CK(cudaMemcpy(dp, &d, sizeof d, cudaMemcpyHostToDevice));
        }
        size_t before = 0, after = 0, nexc = 0, bad = 0;
        std::vector<float> ya, yb;
        for (const Item& it : L) {
            const size_t n = (size_t)it.rows * it.K, ng = n / 32;
            uint8_t *sm, *base;
            uint32_t* off;
            uint4* exc = nullptr;
            CK(cudaMalloc(&sm, n));
            CK(cudaMalloc(&off, n / 2));
            CK(cudaMalloc(&base, ng));
            unsigned cap = (unsigned)(ng / 256 + 16), ne = 0;
            for (;;) {
                CK(cudaMalloc(&exc, (size_t)cap * 64));
                CK(cudaMemset(cnt, 0, 4));
                k_c12_encode<<<(unsigned)((ng + 255) / 256), 256>>>(it.w, ng, sm, off, base, exc, cnt, cap);
                CK(cudaMemcpy(&ne, cnt, 4, cudaMemcpyDeviceToHost));
                if (ne <= cap) break;
                CK(cudaFree(exc));
                cap = ne;
            }
            const C12 c{sm, off, base, exc};
            for (int nt = 1; nt <= 2; nt++) {  // bitwise check against the BF16 kernel
                const size_t smem = (size_t)nt * it.K * 4;
                float *y1 = logits, *y2 = logits + 2 * (size_t)VOCAB;
                if (nt == 1) {
                    k_gemv_bf16<1><<<(it.rows + 31) / 32, 256, smem>>>(it.w, it.rows, it.K, xa, y1, it.rows, nullptr, dp);
                    k_gemv_c12<1><<<(it.rows + 31) / 32, 256, smem>>>(c, it.rows, it.K, xa, y2, it.rows, nullptr, dp);
                } else {
                    k_gemv_bf16<2><<<(it.rows + 31) / 32, 256, smem>>>(it.w, it.rows, it.K, xa, y1, it.rows, nullptr, dp);
                    k_gemv_c12<2><<<(it.rows + 31) / 32, 256, smem>>>(c, it.rows, it.K, xa, y2, it.rows, nullptr, dp);
                }
                ya.resize((size_t)nt * it.rows);
                yb.resize(ya.size());
                CK(cudaMemcpy(ya.data(), y1, ya.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(yb.data(), y2, yb.size() * 4, cudaMemcpyDeviceToHost));
                if (memcmp(ya.data(), yb.data(), ya.size() * 4)) bad++;
            }
            if (bad) { *err = "12-bit weights differ from BF16"; return false; }
            CK(cudaFree(it.w));
            c12m[it.w] = c;
            before += n * 2;
            after += n + n / 2 + ng + (size_t)cap * 64;
            nexc += ne;
        }
        CK(cudaFree(cnt));
        CK(cudaMemset(logits, 0, (size_t)MAXT * VOCAB * 4));
        if (o.verbose)
            fprintf(stderr, "m5: %zu BF16 matrices in 12.25 bits (bit-identical GEMVs checked): %.2f -> %.2f GB, %zu raw groups, %.1f s\n",
                    L.size(), before / 1e9, after / 1e9, nexc, now_s() - t0);
        return true;
    }

    bool any_dev1() const {
        for (auto& b : B) if (b.where == EX_DEV1) return true;
        return false;
    }

    // Hot experts: rank (layer, expert) by calibration counts, give the top ones' up parts to GPU 0 and GPU 1 (in
    // proportion to their free VRAM, alternating), keep every down part and the other up parts in pinned RAM.
    bool load_hot(int has_dev1, std::string* err) {
        std::vector<int> cnt(28 * NEXP, 0);
        bool have = false;
        if (!o.hot_file.empty()) {
            FILE* f = fopen(o.hot_file.c_str(), "rb");
            if (f) { have = fread(cnt.data(), 4, cnt.size(), f) == cnt.size(); fclose(f); }
        }
        if (!have && o.verbose) fprintf(stderr, "m5: no expert counts (%s): hot experts chosen without calibration\n", o.hot_file.c_str());
        std::vector<int> rank(28 * NEXP);
        for (int i = 0; i < 28 * NEXP; i++) rank[i] = i;
        std::stable_sort(rank.begin(), rank.end(), [&](int a, int b) { return cnt[a] > cnt[b]; });
        size_t fr0, tot0, fr1 = 0, tot1 = 0;
        CK(cudaMemGetInfo(&fr0, &tot0));
        const size_t res0 = (size_t)o.dev0_reserve_mb << 20, res1 = 300ull << 20;
        long long cap0 = fr0 > res0 ? (long long)((fr0 - res0) / EX_UP) : 0, cap1 = 0;
        if (has_dev1) {
            CK(cudaSetDevice(1));
            CK(cudaMemGetInfo(&fr1, &tot1));
            cap1 = fr1 > res1 ? (long long)((fr1 - res1) / EX_UP) : 0;
            CK(cudaSetDevice(0));
        }
        if (cap0 + cap1 > 28 * NEXP) { cap1 = std::min<long long>(cap1, 28 * NEXP / 2); cap0 = std::min<long long>(cap0, 28 * NEXP - cap1); }
        for (int l = 0; l < 28; l++) hdev[l].assign(NEXP, -1);
        long long c0 = 0, c1 = 0;
        double tot = 0, held = 0;
        for (int i = 0; i < 28 * NEXP; i++) tot += cnt[i];
        double held0 = 0;
        for (int r : rank) {
            if (c0 >= cap0 && c1 >= cap1) break;
            const int d = o.hot_split ? (c0 < cap0 ? 0 : 1)
                                      : ((c0 < cap0 && (c1 >= cap1 || c0 * cap1 <= c1 * cap0)) ? 0 : 1);
            hdev[r / NEXP][r % NEXP] = (int8_t)d;
            (d ? c1 : c0)++;
            held += cnt[r];
            if (d == 0) held0 += cnt[r];
        }
        hot_cov = tot > 0 ? held / tot : 0;
        const double hot_cov0 = tot > 0 ? held0 / tot : 0;
        nhot0 = (int)c0; nhot1 = (int)c1;
        // pool slots in layer order (one copy per layer and GPU)
        std::vector<int> h0(28 * NEXP, -1), h1(28 * NEXP, -1);
        int base0[29], base1[29];
        int n0 = 0, n1 = 0;
        for (int l = 0; l < 28; l++) {
            base0[l] = n0; base1[l] = n1;
            for (int e = 0; e < NEXP; e++) {
                if (hdev[l][e] == 0) h0[l * NEXP + e] = n0++;
                if (hdev[l][e] == 1) h1[l * NEXP + e] = n1++;
            }
        }
        base0[28] = n0; base1[28] = n1;
        pf.hs0 = h0; pf.hs1 = h1;
        if (n0) CK(cudaMalloc(&pool0, (size_t)n0 * EX_UP));
        hot0 = dalloc<int>(28 * NEXP);
        CK(cudaMemcpy(hot0, h0.data(), h0.size() * 4, cudaMemcpyHostToDevice));
        if (has_dev1 && n1) {
            CK(cudaSetDevice(1));
            CK(cudaMalloc(&pool1, (size_t)n1 * EX_UP));
            CK(cudaMalloc(&hot1, 28 * NEXP * 4));
            CK(cudaMemcpy(hot1, h1.data(), h1.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaSetDevice(0));
        }
        if (o.verbose)
            fprintf(stderr, "m5: hot experts: %d on GPU 0 (%.1f%%), %d on GPU 1 (%.1f%%) (up parts, %.1f + %.1f GB), %d in RAM; calibration picks held %.1f%%\n",
                    n0, 100 * hot_cov0, n1, 100 * (hot_cov - hot_cov0), n0 * (double)EX_UP / 1e9, n1 * (double)EX_UP / 1e9, 28 * NEXP - n0 - n1, 100 * hot_cov);
        uint8_t* stage = nullptr;
        CK(cudaHostAlloc((void**)&stage, (size_t)NEXP * EX_UP, cudaHostAllocPortable));
        const double t1 = now_s();
        size_t loaded = 0;
        for (auto& b : B) {
            if (b.ffn != FFN_MOE) continue;
            const int l = b.moe;
            b.where = EX_HOT;
            b.slot = slots + l;
            int ncold = 0;
            for (int e = 0; e < NEXP; e++) ncold += hdev[l][e] < 0;
            uint8_t *dn = nullptr, *up = nullptr;
            if (cudaHostAlloc((void**)&dn, (size_t)NEXP * EX_DN, cudaHostAllocPortable) != cudaSuccess ||
                (ncold && cudaHostAlloc((void**)&up, (size_t)ncold * EX_UP, cudaHostAllocPortable) != cudaSuccess)) {
                *err = "cannot pin RAM for the experts of layer " + b.fp;
                return false;
            }
            cpu_ex.push_back(dn);
            if (up) cpu_ex.push_back(up);
            hup[l].assign(NEXP, nullptr);
            hdn[l].resize(NEXP);
            std::vector<int> where(NEXP);  // cold index, or staging index (GPU 0 first, then GPU 1)
            int kc = 0, k0 = 0, k1 = 0;
            const int nl0 = base0[l + 1] - base0[l];
            for (int e = 0; e < NEXP; e++) {
                hdn[l][e] = dn + (size_t)e * EX_DN;
                if (hdev[l][e] < 0) { where[e] = kc; hup[l][e] = up + (size_t)kc * EX_UP; kc++; }
                else if (hdev[l][e] == 0) where[e] = k0++;
                else where[e] = nl0 + k1++;
            }
            std::atomic<int> next{0};
            std::vector<std::thread> th;
            for (int i = 0; i < 16; i++)
                th.emplace_back([&] {
                    std::vector<uint8_t> tmp, full(EX_BYTES);
                    for (int e; (e = next.fetch_add(1)) < NEXP;) {
                        load_expert(b.fp + "experts." + std::to_string(e) + ".", full.data(), tmp);
                        memcpy(dn + (size_t)e * EX_DN, full.data() + EX_UP, EX_DN);
                        memcpy((hdev[l][e] < 0 ? up : stage) + (size_t)where[e] * EX_UP, full.data(), EX_UP);
                    }
                });
            for (auto& t : th) t.join();
            if (k0) CK(cudaMemcpy(pool0 + (size_t)base0[l] * EX_UP, stage, (size_t)k0 * EX_UP, cudaMemcpyHostToDevice));
            if (k1) {
                CK(cudaSetDevice(1));
                CK(cudaMemcpy(pool1 + (size_t)base1[l] * EX_UP, stage + (size_t)nl0 * EX_UP, (size_t)k1 * EX_UP, cudaMemcpyHostToDevice));
                CK(cudaSetDevice(0));
            }
            loaded += (size_t)NEXP * EX_BYTES;
            if (o.verbose) fprintf(stderr, "\rm5: experts %5.1f GB (%.1f GB/s)   ", loaded / 1e9, loaded / 1e9 / (now_s() - t1));
        }
        if (o.verbose) fprintf(stderr, "\n");
        cudaFreeHost(stage);
        return true;
    }

    // ---------------------------------------------------------------- one step as a graph
    template <int NT>
    void gemv_bf16(cudaStream_t s, const uint16_t* W, int rows, int K, const float* x, float* y, int ldy, const float* rms_w = nullptr) {
        const size_t sm = (size_t)NT * K * 4;
        auto it = c12m.find(W);
        if (it != c12m.end()) k_gemv_c12<NT><<<(rows + 31) / 32, 256, sm, s>>>(it->second, rows, K, x, y, ldy, rms_w, dp);
        else k_gemv_bf16<NT><<<(rows + 31) / 32, 256, sm, s>>>(W, rows, K, x, y, ldy, rms_w, dp);
    }
    template <int NT, int EPI>
    void gemv_fp8(cudaStream_t s, const uint8_t* W, const uint8_t* S, int rows, int K, const float* x, float* y, int ldy, int min_ctx = 0) {
        const size_t sm = (size_t)NT * (K > 4096 ? 4096 : K) * 4;
        k_gemv_fp8<NT, EPI><<<(rows + 31) / 32, 256, sm, s>>>(W, S, rows, K, x, y, ldy, o.quant, dp, min_ctx);
    }
    WR wr_none() {
        WR w;
        memset(&w, 0, sizeof w);
        w.quant = o.quant;
        return w;
    }
    void wr_set_write(WR& w, const float* u0, const float* u1, const float* ret, const float* wrc) {
        w.upd0 = u0; w.upd1 = u1;
        for (int s = 0; s < 3; s++) { w.ret[s] = ret[s]; w.wr[s] = wrc[s]; }
    }
    void wr_add_read(WR& w, const float* f, const float* nw, float* out, float* outq) {
        const int r = w.nread++;
        for (int s = 0; s < 3; s++) w.f[r][s] = f[s];
        w.nw[r] = nw; w.out[r] = out; w.outq[r] = outq;
    }

    template <int NT>
    void record_step(cudaStream_t s) {
        plab[NT].clear();
        auto P = [&](const char* label) {
            if (!o.prof || plab[NT].size() >= 1024) return;
            k_stamp<<<1, 1, 0, s>>>(pst_d + NT * 1024 + plab[NT].size());
            plab[NT].push_back(label);
        };
        CK(cudaMemcpyAsync(dp, hp, sizeof(DParams), cudaMemcpyHostToDevice, s));
        P("start");
        uint16_t* embd;
        CK(cudaHostGetDevicePointer((void**)&embd, emb_host, 0));
        k_embed<<<MAXT, 256, 0, s>>>(embd, dp, X);
        // pending write of the previous block's output
        const float *pu0 = nullptr, *pu1 = nullptr, *pret = nullptr, *pwr = nullptr;
        for (size_t bi = 0; bi < B.size(); bi++) {
            Block& b = B[bi];
            WR w = wr_none();
            if (pu0) wr_set_write(w, pu0, pu1, pret, pwr);
            wr_add_read(w, b.ar, b.attn_norm, xa, b.mixer == MIX_MQA ? xaq : nullptr);
            if (b.ffn == FFN_MOE) wr_add_read(w, b.sr, b.sc_norm, sc, nullptr);
            k_wr<<<MAXT, 1024, 0, s>>>(X, dp, w);
            P("wr (write + reads)");
            if (dumpX) CK(cudaMemcpyAsync(dumpX + bi * MAXT * 3 * DIM, X, (size_t)MAXT * 3 * DIM * 4, cudaMemcpyDeviceToDevice, s));
            // routed experts: router + latent, post to the worker (or run here)
            if (b.ffn == FFN_MOE && b.where == EX_HOT) {
                gemv_bf16<NT>(s, b.rl_w, 1280, DIM, sc, rl, 1280);
                P("router gemv");
                k_route<<<1, 512, 0, s>>>(rl, b.rbias, 3.16f, rids, rw, latq, slots_d0 + b.moe, TOPK, o.quant, dp);
                P("route (top-k)");
                if (dumpR) CK(cudaMemcpyAsync(dumpR + b.moe * MAXT * TOPK, rids, MAXT * TOPK * 4, cudaMemcpyDeviceToDevice, s));
                if (nhot0) {
                    k_hot_up<<<dim3(NT * TOPK, HID / 32), 256, 0, s>>>(pool0, hot0 + b.moe * NEXP, rids, latq, slots_d0 + b.moe, o.quant, dp);
                    P("hot experts' up (GPU 0)");
                }
                k_hq_signal<<<1, 1, 0, s>>>(slots_d0 + b.moe, dp, 0);
            } else if (b.ffn == FFN_MOE && b.where != EX_NONE) {
                gemv_bf16<NT>(s, b.rl_w, 1280, DIM, sc, rl, 1280);
                P("router gemv");
                const int nzc = b.where == EX_CPU ? o.zc_experts : 0;
                k_route<<<1, 512, 0, s>>>(rl, b.rbias, 3.16f, rids, rw, latq, b.where == EX_DEV0 ? nullptr : slots_d0 + b.moe,
                                          TOPK - nzc, o.quant, dp);
                P("route (top-k)");
                if (dumpR) CK(cudaMemcpyAsync(dumpR + b.moe * MAXT * TOPK, rids, MAXT * TOPK * 4, cudaMemcpyDeviceToDevice, s));
                if (stamps_d && b.where == EX_CPU) k_stamp<<<1, 1, 0, s>>>(stamps_d + b.moe * 8 + 0);
                if (b.where == EX_DEV0) {
                    k_exp_up<<<dim3(MAXT * TOPK, HID / 32), 256, 0, s>>>(b.ex, rids, latq, hq, o.quant, dp, 0, TOPK);
                    k_exp_down<<<dim3(MAXT * TOPK, NG2), 96, 0, s>>>(b.ex, rids, hq, part, dp, 0, TOPK);
                    k_exp_reduce<<<1, 768, 0, s>>>(part, rw, routed, nullptr, dp);
                    P("experts on GPU 0");
                } else if (nzc > 0) {  // the last nzc experts: this GPU reads them from pinned RAM, beside the mixer
                    CK(cudaEventRecord(ev_fork[b.moe], s));
                    CK(cudaStreamWaitEvent(s0b, ev_fork[b.moe], 0));
                    const int i0 = TOPK - nzc;
                    k_zc_stage<<<dim3(MAXT * nzc, (o.zc_blocks + nzc - 1) / nzc), 256, 0, s0b>>>(b.ex_d0, rids, zstage, dp, i0, nzc);
                    k_exp_up<<<dim3(MAXT * nzc, HID / 32), 256, 0, s0b>>>(zstage, zlids, latq, hqz, o.quant, dp, i0, nzc);
                    if (stamps_d) k_stamp<<<1, 1, 0, s0b>>>(stamps_d + b.moe * 8 + 4);
                    k_exp_down<<<dim3(MAXT * nzc, NG2), 96, 0, s0b>>>(b.ex_d0, rids, hqz, partz, dp, i0, nzc);
                    if (stamps_d) k_stamp<<<1, 1, 0, s0b>>>(stamps_d + b.moe * 8 + 1);
                    CK(cudaEventRecord(ev_join[b.moe], s0b));
                    P("fork");
                }
            }
            // mixer
            if (b.mixer == MIX_GDP) {
                gemv_bf16<NT>(s, b.gdp_in, GPROJ, DIM, xa, proj, GPROJ);
                P("gdp in-proj");
                k_gdp<<<GH, 256, 0, s>>>(proj, b.conv_w, b.conv, b.A_log, b.dt_bias, b.o_norm, b.S, gy, b.Ssh, b.convsh, dp);
                P("gdp scan");
                gemv_bf16<NT>(s, b.gdp_wo, DIM, GGATE, gy, mixo, DIM);
                P("gdp out-proj");
            } else {
                gemv_fp8<NT, 0>(s, b.qkv_w, b.qkv_s, QKV, DIM, xaq, qkv, QKV);
                P("mqa qkv");
                gemv_bf16<NT>(s, b.idx_wk, IDXD, DIM, xa, ikraw, IDXD);
                P("mqa indexer k");
                if (o.quant) {
                    k_mqa_prep_fp8<<<MAXT, 256, 0, s>>>(qkv, ikraw, b.idx_kn_w, b.idx_kn_b, b.Kc_q, b.Kc_s, b.Vc_q, b.Vc_s, b.IKc_q, b.IKc_s, dp);
                    P("mqa prep");
                    if (!o.dense_attn) {
                        k_dsa_qprep<<<NT, 1024, 0, s>>>(xa, b.idx_qn_w, b.idx_qn_b, b.idx_wp, dsa_qn, dsa_iw, DSA_TOPK, dp);
                        gemv_fp8<NT, 0>(s, b.idx_wqb_w, b.idx_wqb_s, DSA_NH * IDXD, DIM, dsa_qn, dsa_iq, DSA_NH * IDXD, DSA_TOPK);
                        k_dsa_qfp8<<<dim3(DSA_NH, NT), 32, 0, s>>>(dsa_iq, DSA_TOPK, dp);
                        k_dsa_score<NT><<<(o.max_ctx + 31) / 32, 256, 0, s>>>(dsa_iq, dsa_iw, b.IKc_q, b.IKc_s, dsa_scores, o.max_ctx, DSA_TOPK, dp);
                        k_dsa_topk<<<NT, 1024, 0, s>>>(dsa_scores, dsa_sel, dsa_nsel, o.max_ctx, DSA_TOPK, dp);
                        P("mqa dsa");
                    }
                    k_mqa_attn_fp8<<<dim3(DSA_CH, NT), 256, 0, s>>>(qkv, b.Kc_q, b.Kc_s, b.Vc_q, b.Vc_s, dsa_sel, o.dense_attn ? nullptr : dsa_nsel, pm, pl, po, dp);
                    P("mqa attn");
                    k_mqa_combine<<<NT, 256, 0, s>>>(pm, pl, po, attq, DSA_CH, o.quant, dp);
                    P("mqa combine");
                } else {
                    k_mqa_prep<<<MAXT, 256, 0, s>>>(qkv, ikraw, b.idx_kn_w, b.idx_kn_b, b.Kc, b.Vc, b.IKc, o.quant, dp);
                    P("mqa prep");
                    k_mqa_attn<<<dim3(maxch, MAXT), 256, 0, s>>>(qkv, b.Kc, b.Vc, pm, pl, po, maxch, dp);
                    P("mqa attn");
                    k_mqa_combine<<<MAXT, 256, 0, s>>>(pm, pl, po, attq, maxch, o.quant, dp);
                    P("mqa combine");
                }
                gemv_fp8<NT, 0>(s, b.wo_w, b.wo_s, DIM, NQH * HD, attq, mixo, DIM);
                P("mqa wo");
            }
            if (b.ffn == FFN_NONE) {
                pu0 = mixo; pu1 = nullptr; pret = b.aret; pwr = b.awr;
                continue;
            }
            WR w2 = wr_none();
            wr_set_write(w2, mixo, nullptr, b.aret, b.awr);
            wr_add_read(w2, b.fr, b.ffn_norm, fin, finq);
            k_wr<<<MAXT, 1024, 0, s>>>(X, dp, w2);
            P("wr (write + reads)");
            if (b.ffn == FFN_DENSE) {
                gemv_fp8<NT, 1>(s, b.f1_w, b.f1_s, FHID, DIM, finq, shh, FHID);
                P("dense ffn up");
                gemv_fp8<NT, 0>(s, b.f2_w, b.f2_s, DIM, FHID, shh, shout, DIM);
                P("dense ffn down");
                pu0 = shout; pu1 = nullptr;
            } else {
                gemv_fp8<NT, 1>(s, b.sh1_w, b.sh1_s, SHID, DIM, finq, shh, SHID);
                P("shared expert up");
                gemv_fp8<NT, 0>(s, b.sh2_w, b.sh2_s, DIM, SHID, shh, shout, DIM);
                P("shared expert down");
                if (stamps_d && b.where == EX_CPU) k_stamp<<<1, 1, 0, s>>>(stamps_d + b.moe * 8 + 2);
                if (b.where == EX_HOT)
                    k_slot_wait<<<1, 256, 0, s>>>(slots_d0 + b.moe, routed, dp, waitns + b.moe);
                else if (b.where == EX_CPU) {
                    if (o.zc_experts > 0) CK(cudaStreamWaitEvent(s, ev_join[b.moe], 0));
                    k_exp_combine<<<1, 768, 0, s>>>(partz, rw, routed, slots_d0 + b.moe, TOPK - o.zc_experts, dp, waitns + b.moe);
                } else if (b.where == EX_DEV1)
                    k_slot_wait<<<1, 256, 0, s>>>(slots_d0 + b.moe, routed, dp, waitns + b.moe);
                if (stamps_d && b.where == EX_CPU) k_stamp<<<1, 1, 0, s>>>(stamps_d + b.moe * 8 + 3);
                P(b.where == EX_CPU || b.where == EX_HOT ? "wait CPU / zc join + combine" : b.where == EX_DEV1 ? "wait GPU 1" : "-");
                gemv_bf16<NT>(s, b.up_w, DIM, LAT, routed, rup, DIM, b.rnorm);
                P("latent up-proj");
                pu0 = rup; pu1 = shout;
            }
            pret = b.fret; pwr = b.fwr;
        }
        WR w = wr_none();
        wr_set_write(w, pu0, pu1, pret, pwr);
        wr_add_read(w, rd_f, final_norm, hfin, nullptr);
        k_wr<<<MAXT, 1024, 0, s>>>(X, dp, w);
        if (dumpX) CK(cudaMemcpyAsync(dumpX + 40 * MAXT * 3 * DIM, X, (size_t)MAXT * 3 * DIM * 4, cudaMemcpyDeviceToDevice, s));
        P("wr (write + reads)");
        gemv_bf16<NT>(s, head, VOCAB, DIM, hfin, logits, VOCAB);
        P("lm head");
        k_argmax<<<MAXT, 1024, 0, s>>>(logits, VOCAB, amax, dp);
        P("argmax");
        CK(cudaMemcpyAsync(hout, amax, MAXT * 4, cudaMemcpyDeviceToHost, s));
        if (mtp_on) record_mtp<NT>(s, embd, hfin, amax, P);
        CK(cudaMemcpyAsync(hout + 3 * MAXT, &dp->pad, 4, cudaMemcpyDeviceToHost, s));
    }

    template <int NT>
    void record_dev1(cudaStream_t s) {
        CK(cudaMemcpyAsync(dp1, hp, sizeof(DParams), cudaMemcpyHostToDevice, s));
        for (auto& b : B) {
            if (b.where == EX_HOT) {
                k_slot_in<<<1, 256, 0, s>>>(slots_d1 + b.moe, rids1, rw1, latq1, dp1l, dp1);
                k_hot_up<<<dim3(NT * TOPK, HID / 32), 256, 0, s>>>(pool1, hot1 + b.moe * NEXP, rids1, latq1, slots_d1 + b.moe, o.quant, dp1l);
                k_hq_signal<<<1, 1, 0, s>>>(slots_d1 + b.moe, dp1l, 1);
                continue;
            }
            if (b.where != EX_DEV1) continue;
            k_slot_in<<<1, 256, 0, s>>>(slots_d1 + b.moe, rids1, rw1, latq1, dp1l, dp1);
            k_exp_up<<<dim3(MAXT * TOPK, HID / 32), 256, 0, s>>>(b.ex, rids1, latq1, hq1, o.quant, dp1l, 0, TOPK);
            k_exp_down<<<dim3(MAXT * TOPK, NG2), 96, 0, s>>>(b.ex, rids1, hq1, part1, dp1l, 0, TOPK);
            k_exp_reduce<<<1, 768, 0, s>>>(part1, rw1, nullptr, slots_d1 + b.moe, dp1l);
        }
    }

    void rebuild(int zc, int zcb) {
        o.zc_experts = zc;
        o.zc_blocks = zcb;
        for (auto& g : g0n) if (g) { CK(cudaGraphExecDestroy(g)); g = nullptr; }
        if (g_mtp_chain) { CK(cudaGraphExecDestroy(g_mtp_chain)); g_mtp_chain = nullptr; }
        g0 = nullptr;
        if (s1) {
            CK(cudaSetDevice(1));
            for (auto& g : g1n) if (g) { CK(cudaGraphExecDestroy(g)); g = nullptr; }
            CK(cudaSetDevice(0));
        }
        build_graphs();
    }
    void build_graphs() {
        if (zlids) {
            int l[MAXT * TOPK];
            const int nz = o.zc_experts > 0 ? o.zc_experts : 1;
            for (int t = 0; t < MAXT; t++)
                for (int i = 0; i < TOPK; i++) l[t * TOPK + i] = t * nz + (i - (TOPK - nz) >= 0 ? i - (TOPK - nz) : 0);
            CK(cudaMemcpy(zlids, l, sizeof l, cudaMemcpyHostToDevice));
        }
        // shared memory opt-in for the GEMVs (<= 64 KB for all NT = 1..4)
        CK(cudaFuncSetAttribute(k_gemv_fp8<1, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024));
        CK(cudaFuncSetAttribute(k_gemv_fp8<1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024));
        CK(cudaFuncSetAttribute(k_gemv_fp8<2, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024));
        CK(cudaFuncSetAttribute(k_gemv_fp8<2, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024));
        CK(cudaFuncSetAttribute(k_gemv_fp8<3, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024));
        CK(cudaFuncSetAttribute(k_gemv_fp8<3, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024));
        CK(cudaFuncSetAttribute(k_gemv_fp8<4, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024));
        CK(cudaFuncSetAttribute(k_gemv_fp8<4, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024));
        CK(cudaFuncSetAttribute(k_gemv_c12<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024));
        CK(cudaFuncSetAttribute(k_gemv_bf16<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024));
        auto cap_step = [&](int nt, auto fn) {
            cudaGraph_t g;
            CK(cudaStreamBeginCapture(s0, cudaStreamCaptureModeThreadLocal));
            fn();
            CK(cudaStreamEndCapture(s0, &g));
            CK(cudaGraphInstantiate(&g0n[nt], g, 0));
            CK(cudaGraphDestroy(g));
        };
        cap_step(1, [&] { record_step<1>(s0); });
        cap_step(2, [&] { record_step<2>(s0); });
        cap_step(3, [&] { record_step<3>(s0); });
        cap_step(4, [&] { record_step<4>(s0); });
        g0 = g0n[1];
        if (mtp_on) {
            uint16_t* embd;
            CK(cudaHostGetDevicePointer((void**)&embd, emb_host, 0));
            cudaGraph_t g;
            CK(cudaStreamBeginCapture(s0, cudaStreamCaptureModeThreadLocal));
            CK(cudaMemcpyAsync(dp, hp, sizeof(DParams), cudaMemcpyHostToDevice, s0));
            record_mtp<1>(s0, embd, M.h, nullptr, [](const char*) {});
            CK(cudaStreamEndCapture(s0, &g));
            CK(cudaGraphInstantiate(&g_mtp_chain, g, 0));
            CK(cudaGraphDestroy(g));
        }
        if (s1) {
            CK(cudaSetDevice(1));
            auto cap1 = [&](int nt, auto fn) {
                cudaGraph_t g;
                CK(cudaStreamBeginCapture(s1, cudaStreamCaptureModeThreadLocal));
                fn();
                CK(cudaStreamEndCapture(s1, &g));
                CK(cudaGraphInstantiate(&g1n[nt], g, 0));
                CK(cudaGraphDestroy(g));
            };
            cap1(1, [&] { record_dev1<1>(s1); });
            cap1(2, [&] { record_dev1<2>(s1); });
            cap1(3, [&] { record_dev1<3>(s1); });
            cap1(4, [&] { record_dev1<4>(s1); });
            CK(cudaSetDevice(0));
        }
    }

    // ---------------------------------------------------------------- batched prompt processing
    // The prompt runs block by block for all its tokens. Per MoE layer: route all tokens on the dense stream, the host
    // reads the routes and plans (picks grouped by expert, tiles of <= PF_TT picks, passes of <= CAP rows); the copy
    // stream streams the layer's experts from pinned RAM through a ring of RC chunks of CE experts (down parts, and up
    // parts of the experts no GPU holds); the expert stream runs up + down per pass; GPU 1 runs the up part of the
    // experts it holds and sends the activations back through pinned RAM. Experts hot on GPU 1 come last in each
    // layer's order, so GPU 0 has the other experts' work to do meanwhile.
    struct PfPass { int t0, t1, a, b; bool remote, use64; };     // tiles [t0, t1) of the plan, list positions [a, b)
    struct PfChunk { int l, i0, ne; bool remote; };       // MoE layer, first index in its order, experts, hot on GPU 1
    struct Pf {
        bool ok = false;
        int T = 0, SB = 256, SA = 32, CE = 8, RC = 4, CAP = 2048, maxtiles = 0;
        size_t hb = 2;  // bytes per expert activation (BF16 holds MXFP8 values exactly; fp32 without quantization)
        float *X = nullptr, *xa = nullptr, *xaq = nullptr, *sc = nullptr, *mixo = nullptr, *rl = nullptr, *lat = nullptr,
              *w = nullptr, *routed = nullptr, *rn = nullptr, *z = nullptr, *gy = nullptr, *proj[2] = {}, *qkv = nullptr,
              *ikraw = nullptr, *pm = nullptr, *pl = nullptr, *po = nullptr, *attq = nullptr, *shh = nullptr;
        void* h = nullptr;
        int *ids = nullptr, *toks = nullptr, *nxt = nullptr, *list = nullptr;
        PfTile* tiles = nullptr;
        uint8_t* ring = nullptr;
        DParams* dps = nullptr;
        cudaStream_t sD = nullptr, sE = nullptr, sC = nullptr, sG = nullptr;
        cudaEvent_t evR = nullptr, evD = nullptr, evX = nullptr, evP[2] = {}, evS[2] = {}, evRd[16] = {}, evDn[16] = {};
        int *hids = nullptr, *hlist = nullptr;
        float *hlat = nullptr, *h_z_cpu = nullptr, *h_z_cpu_d0 = nullptr;
        PfTile *htiles = nullptr, *htiles1 = nullptr;
        uint8_t* hrows = nullptr;
        uint32_t *h_sp_mask = nullptr, *h_sp_mask_d0 = nullptr, *h_sp_mask_d1 = nullptr, *d0_sp_mask = nullptr, *d1_sp_mask = nullptr;
        int *h_sp_off = nullptr, *h_sp_off_d0 = nullptr, *h_sp_off_d1 = nullptr, *d0_sp_off = nullptr, *d1_sp_off = nullptr, *d1_sp_cnt = nullptr;
        int *h_sp_tot = nullptr, *h_sp_tot_d0 = nullptr, *h_sp_tot_d1 = nullptr, *d0_sp_tot = nullptr;
        uint16_t *h_sp_val = nullptr, *h_sp_val_d0 = nullptr, *h_sp_val_d1 = nullptr, *d0_sp_val = nullptr, *d1_sp_val = nullptr;
        int d0_sp_val_cap = 0, d1_sp_val_cap = 0;
        std::vector<std::pair<cudaEvent_t, cudaEvent_t>> pc;  // copy stream layer start/end events for --prof
        float* lat1 = nullptr;  // GPU 1
        int* list1 = nullptr;
        PfTile* tiles1 = nullptr;
        void* h1 = nullptr;
        cudaStream_t s1 = nullptr;
        cudaEvent_t ev1 = nullptr;
        std::vector<int> order[28];  // per MoE layer: expert ids, those hot on GPU 1 last
        int nA[28] = {};             // experts before them
        std::vector<PfChunk> seq;    // the chunks of all MoE layers in block order
        int seq0[29] = {};           // first chunk of MoE layer l (seq0[l + 1]: end)
        std::vector<int> hs0, hs1;   // pool slot of (layer, expert) on GPU 0 / GPU 1, or -1
        long long kC = 0, kE = 0;    // chunks copied / computed in this call (ring slot = k % RC)
        long long prof_exps = 0, prof_cpu_exps = 0, prof_cpu_picks = 0, prof_bytes = 0;
        double prof_cpu_wait_ms = 0;
        double t_last = 0;
        std::vector<void*> dmem, hmem, dmem1;
        std::vector<std::pair<const char*, cudaEvent_t>> pd, pe;  // profiling marks on the dense / expert stream
        std::vector<cudaEvent_t> evpool;
        size_t evn = 0;
    } pf;

    template <class T> bool pf_dalloc(T*& p, size_t n, std::vector<void*>& v) {
        if (cudaMalloc((void**)&p, n * sizeof(T)) != cudaSuccess) { p = nullptr; cudaGetLastError(); return false; }
        v.push_back(p);
        return true;
    }
    template <class T> bool pf_halloc(T*& p, size_t n) {
        if (cudaHostAlloc((void**)&p, n * sizeof(T), cudaHostAllocPortable) != cudaSuccess) { p = nullptr; cudaGetLastError(); return false; }
        pf.hmem.push_back(p);
        return true;
    }
    template <class T> bool pf_hmalloc(T*& p, size_t n) {
        if (cudaHostAlloc((void**)&p, n * sizeof(T), cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) { p = nullptr; cudaGetLastError(); return false; }
        pf.hmem.push_back(p);
        return true;
    }
    void pf_free() {
        for (void* q : pf.dmem) cudaFree(q);
        for (void* q : pf.hmem) cudaFreeHost(q);
        if (!pf.dmem1.empty()) { cudaSetDevice(1); for (void* q : pf.dmem1) cudaFree(q); cudaSetDevice(0); }
        pf.dmem.clear(); pf.hmem.clear(); pf.dmem1.clear();
        pf.ok = false;
    }

    bool pf_alloc() {
        Pf& f = pf;
        if (!o.hot || o.no_experts || f.hs0.empty()) return false;
        f.T = std::max(std::min(o.max_ctx, o.pf_max), max_slots > 1 ? M5_MAX_BATCH : 1);
        f.SA = std::max(1, o.pf_sa);
        f.SB = std::max(f.SA, o.pf_sb / f.SA * f.SA);
        f.CE = std::max(1, o.pf_ce);
        f.RC = std::min(std::max(2, o.pf_rc), 16);
        f.CAP = std::max(PF_TT, o.pf_cap);
        f.hb = o.quant ? 2 : 4;
        const size_t T = f.T;
        f.maxtiles = (int)(T * TOPK / PF_TT + NEXP + 64);
        size_t fr0, tot0;
        CK(cudaMemGetInfo(&fr0, &tot0));
        bool ok = true;
        auto& D = f.dmem;
        ok = ok && pf_dalloc(f.X, T * 3 * DIM, D) && pf_dalloc(f.xa, T * DIM, D) && pf_dalloc(f.xaq, T * DIM, D) &&
             pf_dalloc(f.sc, T * DIM, D) && pf_dalloc(f.mixo, T * DIM, D) && pf_dalloc(f.rl, T * 1280, D) &&
             pf_dalloc(f.lat, T * LAT, D) && pf_dalloc(f.w, T * TOPK, D) && pf_dalloc(f.ids, T * TOPK, D) &&
             pf_dalloc(f.routed, T * LAT, D) && pf_dalloc(f.rn, T * LAT, D) && pf_dalloc(f.z, T * TOPK * LAT, D) &&
             pf_dalloc(f.gy, T * GGATE, D) && pf_dalloc(f.proj[0], (size_t)f.SB * GPROJ, D) &&
             pf_dalloc(f.proj[1], (size_t)f.SB * GPROJ, D) && pf_dalloc(f.qkv, (size_t)f.SB * QKV, D) &&
             pf_dalloc(f.ikraw, (size_t)f.SB * IDXD, D) &&
             (o.quant || (pf_dalloc(f.pm, (size_t)f.SA * maxch * NQH, D) &&
                          pf_dalloc(f.pl, (size_t)f.SA * maxch * NQH, D) &&
                          pf_dalloc(f.po, (size_t)f.SA * maxch * NQH * HD, D))) &&
             pf_dalloc(f.attq, (size_t)f.SB * NQH * HD, D) && pf_dalloc(f.shh, (size_t)f.SB * FHID, D) &&
             pf_dalloc(f.toks, T, D) && pf_dalloc(f.nxt, T, D) && pf_dalloc(f.list, T * TOPK, D) &&
             pf_dalloc(f.tiles, (size_t)f.maxtiles, D) && pf_dalloc(f.dps, 1 + 2 * T, D);
        uint8_t* hbuf = nullptr;
        ok = ok && pf_dalloc(hbuf, (size_t)f.CAP * HID * f.hb, D);
        f.h = hbuf;
        static_assert(EX_UP == EX_DN, "ring slot packing assumes EX_UP == EX_DN");
        ok = ok && pf_dalloc(f.ring, (size_t)f.RC * f.CE * EX_DN, D);
        ok = ok && pf_halloc(f.hids, T * TOPK) && pf_halloc(f.hlist, T * TOPK) && pf_halloc(f.hlat, T * LAT) &&
             pf_halloc(f.htiles, (size_t)f.maxtiles) && pf_halloc(f.htiles1, (size_t)f.maxtiles) &&
             pf_hmalloc(f.h_z_cpu, T * TOPK * LAT);
        if (ok) CK(cudaHostGetDevicePointer((void**)&f.h_z_cpu_d0, f.h_z_cpu, 0));
        size_t fr1 = 0, tot1 = 0;
        if (ok && nhot1 > 0) {
            if (o.quant) {
                f.d0_sp_val_cap = (int)(T * TOPK * (HID / 4));
                ok = has_dev1 && pf_hmalloc(f.h_sp_mask, T * TOPK * (HID / 32)) &&
                     pf_hmalloc(f.h_sp_off, T * TOPK) && pf_hmalloc(f.h_sp_val, T * TOPK * HID + 8) &&
                     pf_hmalloc(f.h_sp_tot, 4) &&
                     pf_dalloc(f.d0_sp_mask, T * TOPK * (HID / 32), D) &&
                     pf_dalloc(f.d0_sp_off, T * TOPK, D) &&
                     pf_dalloc(f.d0_sp_val, (size_t)f.d0_sp_val_cap + 8, D) &&
                     pf_dalloc(f.d0_sp_tot, 1, D);
                if (ok) {
                    CK(cudaHostGetDevicePointer((void**)&f.h_sp_mask_d0, f.h_sp_mask, 0));
                    CK(cudaHostGetDevicePointer((void**)&f.h_sp_off_d0, f.h_sp_off, 0));
                    CK(cudaHostGetDevicePointer((void**)&f.h_sp_val_d0, f.h_sp_val, 0));
                    CK(cudaHostGetDevicePointer((void**)&f.h_sp_tot_d0, f.h_sp_tot, 0));
                }
            } else {
                ok = has_dev1 && pf_halloc(f.hrows, T * TOPK * HID * f.hb);
            }
            if (ok) {
                CK(cudaSetDevice(1));
                uint8_t* h1b = nullptr;
                f.d1_sp_val_cap = (int)(T * TOPK * (HID / 2));
                ok = pf_dalloc(f.lat1, T * LAT, f.dmem1) && pf_dalloc(f.list1, T * TOPK, f.dmem1) &&
                     pf_dalloc(f.tiles1, (size_t)f.maxtiles, f.dmem1) && pf_dalloc(h1b, (size_t)f.CAP * HID * f.hb, f.dmem1) &&
                     (!o.quant || (pf_dalloc(f.d1_sp_cnt, 1, f.dmem1) && pf_dalloc(f.d1_sp_mask, T * TOPK * (HID / 32), f.dmem1) &&
                                   pf_dalloc(f.d1_sp_off, T * TOPK, f.dmem1) && pf_dalloc(f.d1_sp_val, (size_t)f.d1_sp_val_cap + 8, f.dmem1)));
                f.h1 = h1b;
                if (ok) {
                    if (o.quant) {
                        CK(cudaHostGetDevicePointer((void**)&f.h_sp_mask_d1, f.h_sp_mask, 0));
                        CK(cudaHostGetDevicePointer((void**)&f.h_sp_off_d1, f.h_sp_off, 0));
                        CK(cudaHostGetDevicePointer((void**)&f.h_sp_val_d1, f.h_sp_val, 0));
                        CK(cudaHostGetDevicePointer((void**)&f.h_sp_tot_d1, f.h_sp_tot, 0));
                    }
                    CK(cudaStreamCreateWithFlags(&f.s1, cudaStreamNonBlocking));
                    CK(cudaEventCreateWithFlags(&f.ev1, cudaEventDisableTiming));
                    CK(cudaFuncSetAttribute(k_pf_up<float>, cudaFuncAttributeMaxDynamicSharedMemorySize, PF_TT * PF_XS * 4));
                    CK(cudaFuncSetAttribute(k_pf_up<uint16_t>, cudaFuncAttributeMaxDynamicSharedMemorySize, PF_TT * PF_XS * 4));
                }
                CK(cudaMemGetInfo(&fr1, &tot1));
                CK(cudaSetDevice(0));
            }
        }
        if (!ok) {
            pf_free();
            if (o.verbose) fprintf(stderr, "m5: batched prompt path disabled (not enough memory for its buffers)\n");
            return false;
        }
        CK(cudaFuncSetAttribute(k_pf_up<float>, cudaFuncAttributeMaxDynamicSharedMemorySize, PF_TT * PF_XS * 4));
        CK(cudaFuncSetAttribute(k_pf_up<uint16_t>, cudaFuncAttributeMaxDynamicSharedMemorySize, PF_TT * PF_XS * 4));
        int prio_lo = 0, prio_hi = 0;
        CK(cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi));
        CK(cudaStreamCreateWithFlags(&f.sD, cudaStreamNonBlocking));
        CK(cudaStreamCreateWithPriority(&f.sE, cudaStreamNonBlocking, prio_hi));
        CK(cudaStreamCreateWithPriority(&f.sC, cudaStreamNonBlocking, prio_hi));
        CK(cudaStreamCreateWithFlags(&f.sG, cudaStreamNonBlocking));
        for (cudaEvent_t* e : {&f.evR, &f.evD, &f.evX, &f.evP[0], &f.evP[1], &f.evS[0], &f.evS[1]}) CK(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
        for (int i = 0; i < f.RC; i++) {
            CK(cudaEventCreateWithFlags(&f.evRd[i], cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&f.evDn[i], cudaEventDisableTiming));
        }
        // per MoE layer: the order (GPU 1's hot experts last) and its chunks
        f.seq.clear();
        for (auto& b : B) {
            if (b.ffn != FFN_MOE) continue;
            const int l = b.moe;
            f.order[l].clear();
            for (int e = 0; e < NEXP; e++) if (hdev[l][e] != 1) f.order[l].push_back(e);
            f.nA[l] = (int)f.order[l].size();
            for (int e = 0; e < NEXP; e++) if (hdev[l][e] == 1) f.order[l].push_back(e);
            f.seq0[l] = (int)f.seq.size();
            for (int i = 0; i < f.nA[l]; i += f.CE) f.seq.push_back({l, i, std::min(f.CE, f.nA[l] - i), false});
            for (int i = f.nA[l]; i < NEXP; i += f.CE) f.seq.push_back({l, i, std::min(f.CE, NEXP - i), true});
            f.seq0[l + 1] = (int)f.seq.size();
        }
        size_t fa, ta;
        CK(cudaMemGetInfo(&fa, &ta));
        f.ok = true;
        if (o.verbose)
            fprintf(stderr, "m5: batched prompt path: up to %d tokens per pass, %.0f MB on GPU 0 (%.0f MB left free)%s\n", f.T,
                    (fr0 - fa) / 1e6, fa / 1e6, nhot1 ? (", GPU 1 left " + std::to_string((long long)(fr1 / 1000000)) + " MB free").c_str() : "");
        return true;
    }

    void gemm_c(cudaStream_t s, const uint16_t* W, int rows, int K, const float* X, int ldx, float* Y, int ldy, int T) {
        GW g;
        memset(&g, 0, sizeof g);
        auto it = c12m.find(W);
        if (o.quant) {
            const dim3 grid((T + TC_M - 1) / TC_M, (rows + TC_N - 1) / TC_N);
            if (it != c12m.end()) { g.c = it->second; k_gemm_tc<0><<<grid, 512, 0, s>>>(g, rows, K, X, ldx, Y, ldy, T); }
            else { g.bf = W; k_gemm_tc<2><<<grid, 512, 0, s>>>(g, rows, K, X, ldx, Y, ldy, T); }
        } else {
            const dim3 grid((rows + GB_M - 1) / GB_M, (T + GB_N - 1) / GB_N);
            if (it != c12m.end()) { g.c = it->second; k_gemm<0><<<grid, 256, 0, s>>>(g, rows, K, X, ldx, Y, ldy, T); }
            else { g.bf = W; k_gemm<2><<<grid, 256, 0, s>>>(g, rows, K, X, ldx, Y, ldy, T); }
        }
    }
    void gemm_8(cudaStream_t s, const uint8_t* W, const uint8_t* S, int rows, int K, const float* X, int ldx, float* Y, int ldy, int T) {
        GW g;
        memset(&g, 0, sizeof g);
        g.w8 = W; g.s8 = S;
        if (o.quant) k_gemm_tc<1><<<dim3((T + TC_M - 1) / TC_M, (rows + TC_N - 1) / TC_N), 512, 0, s>>>(g, rows, K, X, ldx, Y, ldy, T);
        else k_gemm<1><<<dim3((rows + GB_M - 1) / GB_M, (T + GB_N - 1) / GB_N), 256, 0, s>>>(g, rows, K, X, ldx, Y, ldy, T);
    }

    static const char* c_remote_label(bool remote, int phase) {
        return phase == 0 ? (remote ? "wait copy / GPU 1 (GPU-1 chunks)" : "wait copy (chunks)") : (remote ? "compute (GPU-1 chunks: down)" : "compute (chunks: up + down)");
    }
    // Each ring slot holds f.CE * EX_DN (~26.7 MB): Hot chunks use [0..CE) for dn; Cold chunks (<= CE/2) use [0..CE/2) dn, [CE/2..CE) up.
    uint8_t* pf_ring_dn(int slot) { return pf.ring + (size_t)slot * pf.CE * EX_DN; }
    uint8_t* pf_ring_up(int slot) { return pf_ring_dn(slot) + (size_t)(pf.CE / 2) * EX_DN; }

    template <typename HT>
    void pf_launch_up(cudaStream_t s, const PfTile* tiles, int nt, const int* list, const float* lat, void* h, bool use64 = false) {
        if constexpr (std::is_same<HT, uint16_t>::value) {
            if (use64) k_pf_up_tc64<<<dim3(nt, HID / 128), 256, 0, s>>>(tiles, list, lat, (uint16_t*)h);
            else k_pf_up_tc<<<dim3(nt, HID / 128), 128, 0, s>>>(tiles, list, lat, (uint16_t*)h);
        } else {
            k_pf_up<float><<<dim3(nt, HID / 32 / PF_RB), 256, PF_TT * PF_XS * 4, s>>>(tiles, list, lat, (float*)h, 0);
        }
    }
    template <typename HT>
    void pf_launch_down(cudaStream_t s, const PfTile* tiles, int nt, const int* list, const void* h, float* z, bool use64 = false) {
        if constexpr (std::is_same<HT, uint16_t>::value) {
            if (use64) k_pf_down_tc64<<<dim3(nt, LAT / 128), 256, 0, s>>>(tiles, list, (const uint16_t*)h, z);
            else k_pf_down_tc<<<dim3(nt, LAT / 128), 128, 0, s>>>(tiles, list, (const uint16_t*)h, z);
        } else {
            k_pf_down<float><<<dim3(nt, LAT / 64), 64, 0, s>>>(tiles, list, (const float*)h, z);
        }
    }

    // Active plan built by pf_experts_begin() and finished by pf_experts_combine():
    // Three-way simultaneous parallelism per MoE layer:
    //   1. GPU 0 (sD + sE + sC): dense mixer/shared + Hot0 + high-pick Cold + Hot1 down
    //   2. GPU 1 (s1):           Hot1 up + VRAM sparse pack + coalesced uint4 D2H push
    //   3. CPU (14 threads):     low-pick Cold experts computed in RAM with sparse w2t (zero PCIe weight transfer!)
    struct PfActChunk { int i0, ne; bool remote, use64; };
    struct PfPlan {
        int l = 0, n = 0, P = 0, cstart = 0, ncpu_picks = 0;
        std::vector<PfCpuExp> cpu_exps;
        cudaEvent_t evC0 = nullptr, evC1 = nullptr;
    } pf_plan;

    void pf_experts_start(int l, int n) {
        Pf& f = pf;
        PfPlan& pl = pf_plan;
        CK(cudaEventSynchronize(f.evR));
        pl.l = l; pl.n = n; pl.P = n * TOPK;
        const int P = pl.P;
        const bool use64_hot = o.quant && n >= 1024;
        const int pf_tt_hot = use64_hot ? PF_TT_64 : (o.quant ? PF_TT_TC : PF_TT);
        const int pf_tt_cold = o.quant ? PF_TT_TC : PF_TT;
        std::vector<int> cnt(NEXP, 0), start(NEXP, 0), fill(NEXP, 0);
        for (int i = 0; i < P; i++) cnt[f.hids[i]]++;

        // Partition active Cold experts: offload lowest-pick Cold experts to 14-thread CPU up to o.pf_cpu_mb RAM-read budget
        std::vector<int> cold_all;
        cold_all.reserve(NEXP);
        for (int e = 0; e < NEXP; e++) if (cnt[e] > 0 && hdev[l][e] < 0) cold_all.push_back(e);
        std::vector<uint8_t> on_cpu(NEXP, 0);
        std::vector<int> cpu_list;
        if (o.pf_cpu_mb > 0 && !cold_all.empty()) {
            std::vector<int> by_cnt = cold_all;
            std::stable_sort(by_cnt.begin(), by_cnt.end(), [&](int a, int b) { return cnt[a] < cnt[b]; });
            const double budget = (double)o.pf_cpu_mb;
            double used = 0.0;
            for (int e : by_cnt) {
                if (cnt[e] > 32) break;
                const double cost = 1.67 + 0.22 * cnt[e];  // w1 read once (1.67 MB) + ~13% sparse w2t per pick
                if (used + cost > budget) break;
                used += cost;
                on_cpu[e] = 1;
                cpu_list.push_back(e);
            }
            // Run heaviest CPU experts first so 1-pick experts fill any thread load tail
            std::sort(cpu_list.begin(), cpu_list.end(), [&](int a, int b) { return cnt[a] > cnt[b]; });
        }

        // Order active experts as [Hot0, Cold_GPU, Hot1, Cold_CPU] so Hot1 and Cold_CPU picks are each contiguous
        std::vector<int> act;
        act.reserve(NEXP);
        for (int e = 0; e < NEXP; e++) if (cnt[e] > 0 && hdev[l][e] == 0) act.push_back(e);
        const int nAct0 = (int)act.size();
        for (int e : cold_all) if (!on_cpu[e]) act.push_back(e);
        const int nActA = (int)act.size();
        for (int e = 0; e < NEXP; e++) if (cnt[e] > 0 && hdev[l][e] == 1) act.push_back(e);
        const int nActG = (int)act.size();  // end of GPU experts (Hot0 + Cold_GPU + Hot1)
        for (int e : cpu_list) act.push_back(e);
        const int nAct = (int)act.size();
        f.prof_exps += nAct;
        f.prof_cpu_exps += (int)cpu_list.size();

        int pos = 0, hstart = 0, hend = 0;
        for (int i = 0; i < nAct; i++) {
            if (i == nActA) hstart = pos;
            if (i == nActG) hend = pos;
            start[act[i]] = pos;
            pos += cnt[act[i]];
        }
        if (nActA == nAct) hstart = pos;
        if (nActG == nAct) hend = pos;
        pl.cstart = hend;
        pl.ncpu_picks = P - hend;
        f.prof_cpu_picks += pl.ncpu_picks;
        for (int i = 0; i < P; i++) { const int e = f.hids[i]; f.hlist[start[e] + fill[e]++] = i; }

        // 1. Launch CPU offload IMMEDIATELY so all 14 cores run in parallel with GPU 0 + GPU 1 + PCIe!
        pl.cpu_exps.clear();
        if (pl.ncpu_picks > 0) {
            pl.cpu_exps.reserve(cpu_list.size());
            int off = 0;
            for (int e : cpu_list) {
                pl.cpu_exps.push_back({hup[l][e], hdn[l][e], start[e], cnt[e], off});
                off += cnt[e];
            }
            cpu_prefill_start(pl.cpu_exps.data(), (int)pl.cpu_exps.size(), f.hlist, f.hlat, n, f.h_z_cpu, o.quant);
        }

        // Build balanced ~27 MB GPU chunks: Hot0 + Cold_GPU interleaved, then Hot1 last
        std::vector<PfActChunk> ch0, chC, ch1, chunks;
        for (int i = 0; i < nAct0; i += f.CE) ch0.push_back({i, std::min(f.CE, nAct0 - i), false, use64_hot});
        const int ceC = std::max(1, f.CE / 2);
        for (int i = nAct0; i < nActA; i += ceC) chC.push_back({i, std::min(ceC, nActA - i), false, false});
        for (int i = nActA; i < nActG; i += f.CE) ch1.push_back({i, std::min(f.CE, nActG - i), true, use64_hot});
        size_t i0 = 0, iC = 0;
        if (!ch0.empty()) chunks.push_back(ch0[i0++]);
        while (i0 < ch0.size() || iC < chC.size()) {
            if (iC < chC.size()) chunks.push_back(chC[iC++]);
            if (i0 < ch0.size()) chunks.push_back(ch0[i0++]);
        }
        for (const auto& c : ch1) chunks.push_back(c);
        const int nch = (int)chunks.size();
        const long long base_k = f.kC;

        std::vector<std::vector<PfPass>> passes(nch);
        int nt = 0;
        for (int ci = 0; ci < nch; ci++) {
            const PfActChunk& c = chunks[ci];
            const int tt = c.use64 ? pf_tt_hot : pf_tt_cold;
            const int slot = (int)((base_k + ci) % f.RC);
            uint8_t *up = pf_ring_up(slot), *dn = pf_ring_dn(slot);
            PfPass cur{nt, nt, -1, -1, c.remote, c.use64};
            int rows = 0;
            for (int i = 0; i < c.ne; i++) {
                const int e = act[c.i0 + i], ce = cnt[e];
                for (int j = 0; j < ce; j += tt) {
                    const int tn = std::min(tt, ce - j), p0 = start[e] + j;
                    if (rows + tn > f.CAP) { passes[ci].push_back(cur); cur = {nt, nt, -1, -1, c.remote, c.use64}; rows = 0; }
                    if (cur.a < 0) cur.a = p0;
                    PfTile& t = f.htiles[nt++];
                    const int s0 = f.hs0[l * NEXP + e];
                    t.up = c.remote ? nullptr : s0 >= 0 ? pool0 + (size_t)s0 * EX_UP : up + (size_t)i * EX_UP;
                    t.dn = dn + (size_t)i * EX_DN;
                    t.start = p0; t.n = tn; t.row = p0 - cur.a; t.pad = 0;
                    rows += tn;
                    cur.t1 = nt; cur.b = p0 + tn;
                }
            }
            if (cur.t1 > cur.t0) passes[ci].push_back(cur);
        }

        // 2. Launch GPU 1 IMMEDIATELY for Hot1 picks [hstart, hend)
        const size_t rowb = (size_t)HID * f.hb;
        const int nrows1 = hend - hstart;
        if (nrows1 > 0) {
            std::vector<PfPass> p1;
            int nt1 = 0, rows = 0;
            PfPass cur{0, 0, -1, -1, true, use64_hot};
            for (int i = nActA; i < nActG; i++) {
                const int e = act[i], ce = cnt[e];
                for (int j = 0; j < ce; j += pf_tt_hot) {
                    const int tn = std::min(pf_tt_hot, ce - j), p0 = start[e] + j;
                    if (rows + tn > f.CAP) { p1.push_back(cur); cur = {nt1, nt1, -1, -1, true, use64_hot}; rows = 0; }
                    if (cur.a < 0) cur.a = p0;
                    PfTile& t = f.htiles1[nt1++];
                    t.up = pool1 + (size_t)f.hs1[l * NEXP + e] * EX_UP;
                    t.dn = nullptr;
                    t.start = p0; t.n = tn; t.row = p0 - cur.a; t.pad = 0;
                    rows += tn;
                    cur.t1 = nt1; cur.b = p0 + tn;
                }
            }
            if (cur.t1 > cur.t0) p1.push_back(cur);
            CK(cudaSetDevice(1));
            CK(cudaMemcpyAsync(f.lat1, f.hlat, (size_t)n * LAT * 4, cudaMemcpyHostToDevice, f.s1));
            CK(cudaMemcpyAsync(f.list1, f.hlist, (size_t)P * 4, cudaMemcpyHostToDevice, f.s1));
            CK(cudaMemcpyAsync(f.tiles1, f.htiles1, (size_t)nt1 * sizeof(PfTile), cudaMemcpyHostToDevice, f.s1));
            if (o.quant) CK(cudaMemsetAsync(f.d1_sp_cnt, 0, 4, f.s1));
            for (const PfPass& p : p1) {
                if (o.quant) {
                    pf_launch_up<uint16_t>(f.s1, f.tiles1 + p.t0, p.t1 - p.t0, f.list1, f.lat1, f.h1, p.use64);
                    k_pf_pack_sparse<<<p.b - p.a, 256, 0, f.s1>>>((const uint16_t*)f.h1, p.a - hstart, f.d1_sp_mask,
                                                                  f.d1_sp_off, f.d1_sp_val, f.h_sp_val_d1, f.d1_sp_val_cap, f.d1_sp_cnt);
                } else {
                    pf_launch_up<float>(f.s1, f.tiles1 + p.t0, p.t1 - p.t0, f.list1, f.lat1, f.h1);
                    CK(cudaMemcpyAsync(f.hrows + (size_t)(p.a - hstart) * rowb, f.h1, (size_t)(p.b - p.a) * rowb, cudaMemcpyDeviceToHost, f.s1));
                }
            }
            if (o.quant) {
                k_pf_push_sparse<<<4, 256, 0, f.s1>>>(f.d1_sp_mask, f.d1_sp_off, f.d1_sp_val, f.d1_sp_cnt,
                                                      f.h_sp_mask_d1, f.h_sp_off_d1, f.h_sp_val_d1, f.h_sp_tot_d1, nrows1, f.d1_sp_val_cap);
            }
            CK(cudaEventRecord(f.ev1, f.s1));
            (void)cudaStreamQuery(f.s1);
            CK(cudaSetDevice(0));
        }

        // 3. Stream GPU chunks on sC + compute on sE (overlapped with sD mixer + shared expert!)
        auto copy_chunk = [&](int ci) {
            const PfActChunk& c = chunks[ci];
            const long long gk = base_k + ci;
            const int slot = (int)(gk % f.RC);
            if (gk >= f.RC) CK(cudaStreamWaitEvent(f.sC, f.evDn[slot], 0));
            uint8_t *d0 = nullptr;
            const uint8_t* s0 = nullptr;
            size_t n0 = 0;
            auto add = [&](uint8_t* d, const uint8_t* s, size_t nb) {
                f.prof_bytes += (long long)nb;
                if (n0 && d == d0 + n0 && s == s0 + n0) { n0 += nb; return; }
                if (n0) CK(cudaMemcpyAsync(d0, s0, n0, cudaMemcpyHostToDevice, f.sC));
                d0 = d; s0 = s; n0 = nb;
            };
            uint8_t *up = pf_ring_up(slot), *dn = pf_ring_dn(slot);
            for (int i = 0; i < c.ne; i++) add(dn + (size_t)i * EX_DN, hdn[l][act[c.i0 + i]], EX_DN);
            if (!c.remote)
                for (int i = 0; i < c.ne; i++) {
                    const int e = act[c.i0 + i];
                    if (f.hs0[l * NEXP + e] < 0) add(up + (size_t)i * EX_UP, hup[l][e], EX_UP);
                }
            if (n0) CK(cudaMemcpyAsync(d0, s0, n0, cudaMemcpyHostToDevice, f.sC));
            CK(cudaEventRecord(f.evRd[slot], f.sC));
        };
        pl.evC0 = pl.evC1 = nullptr;
        if (o.prof) {
            auto get_ev = [&]() {
                if (f.evn == f.evpool.size()) { cudaEvent_t e; CK(cudaEventCreate(&e)); f.evpool.push_back(e); }
                return f.evpool[f.evn++];
            };
            pl.evC0 = get_ev(); pl.evC1 = get_ev();
            CK(cudaEventRecord(pl.evC0, f.sC));
        }
        int c_next = 0;
        while (c_next < f.RC && c_next < nch) copy_chunk(c_next++);
        (void)cudaStreamQuery(f.sC);
        CK(cudaStreamWaitEvent(f.sE, f.evR, 0));
        pf_mark(f.pe, nullptr, f.sE);
        CK(cudaMemcpyAsync(f.list, f.hlist, (size_t)P * 4, cudaMemcpyHostToDevice, f.sE));
        CK(cudaMemcpyAsync(f.tiles, f.htiles, (size_t)nt * sizeof(PfTile), cudaMemcpyHostToDevice, f.sE));
        bool waited = false;
        for (int ci = 0; ci < nch; ci++) {
            while (c_next < ci + f.RC && c_next < nch) copy_chunk(c_next++);
            const int slot = (int)((base_k + ci) % f.RC);
            CK(cudaStreamWaitEvent(f.sE, f.evRd[slot], 0));
            pf_mark(f.pe, c_remote_label(chunks[ci].remote, 0), f.sE);
            for (const PfPass& p : passes[ci]) {
                const int ntp = p.t1 - p.t0;
                if (p.remote) {
                    if (!waited) {
                        if (o.quant) {
                            CK(cudaStreamWaitEvent(f.sE, f.ev1, 0));
                            pf_mark(f.pe, "wait GPU 1 (ev1)", f.sE);
                            k_pf_stage_sparse<<<8, 256, 0, f.sE>>>(f.h_sp_mask_d0, f.h_sp_off_d0, f.h_sp_val_d0, f.h_sp_tot_d0,
                                                                   f.d0_sp_mask, f.d0_sp_off, f.d0_sp_val, f.d0_sp_tot, nrows1, f.d0_sp_val_cap);
                            pf_mark(f.pe, "stage GPU-1 sparse", f.sE);
                        } else {
                            CK(cudaEventSynchronize(f.ev1));
                        }
                        waited = true;
                    }
                    if (o.quant) {
                        k_pf_unpack_sparse<<<p.b - p.a, 256, 0, f.sE>>>(f.d0_sp_mask, f.d0_sp_off, f.d0_sp_val, f.h_sp_val_d0,
                                                                        f.d0_sp_tot, f.d0_sp_val_cap, (uint16_t*)f.h, p.a - hstart);
                        pf_mark(f.pe, "unpack GPU-1 sparse", f.sE);
                    } else {
                        CK(cudaMemcpyAsync(f.h, f.hrows + (size_t)(p.a - hstart) * rowb, (size_t)(p.b - p.a) * rowb, cudaMemcpyHostToDevice, f.sE));
                    }
                } else if (o.quant) pf_launch_up<uint16_t>(f.sE, f.tiles + p.t0, ntp, f.list, f.lat, f.h, p.use64);
                else pf_launch_up<float>(f.sE, f.tiles + p.t0, ntp, f.list, f.lat, f.h);
                if (o.quant) pf_launch_down<uint16_t>(f.sE, f.tiles + p.t0, ntp, f.list, f.h, f.z, p.use64);
                else pf_launch_down<float>(f.sE, f.tiles + p.t0, ntp, f.list, f.h, f.z);
            }
            CK(cudaEventRecord(f.evDn[slot], f.sE));
            pf_mark(f.pe, c_remote_label(chunks[ci].remote, 1), f.sE);
        }
        if (o.prof) { CK(cudaEventRecord(pl.evC1, f.sC)); f.pc.push_back({pl.evC0, pl.evC1}); }
        (void)cudaStreamQuery(f.sC);
        (void)cudaStreamQuery(f.sE);
        f.kC = base_k + nch;
    }

    void pf_experts_combine() {
        Pf& f = pf;
        PfPlan& pl = pf_plan;
        if (pl.ncpu_picks > 0) {
            const double tw0 = now_s();
            cpu_prefill_wait();
            f.prof_cpu_wait_ms += (now_s() - tw0) * 1e3;
            k_pf_scatter_z<<<8, 192, 0, f.sE>>>(f.h_z_cpu_d0, f.list + pl.cstart, f.z, pl.ncpu_picks);
            pf_mark(f.pe, "scatter CPU z", f.sE);
        }
        k_pf_combine<<<pl.n, LAT, 0, f.sE>>>(f.z, f.w, f.routed);
        pf_mark(f.pe, "combine", f.sE);
        CK(cudaEventRecord(f.evX, f.sE));
    }

    void pf_mark(std::vector<std::pair<const char*, cudaEvent_t>>& v, const char* label, cudaStream_t s) {
        if (!o.prof) return;
        if (pf.evn == pf.evpool.size()) { cudaEvent_t e; CK(cudaEventCreate(&e)); pf.evpool.push_back(e); }
        cudaEvent_t e = pf.evpool[pf.evn++];
        CK(cudaEventRecord(e, s));
        v.push_back({label, e});
    }
    void pf_report() {
        if (!o.prof) return;
        for (int which = 0; which < 2; which++) {
            auto& v = which ? pf.pe : pf.pd;
            std::vector<std::pair<std::string, double>> acc;
            double tot = 0;
            for (size_t i = 1; i < v.size(); i++) {
                float ms;
                CK(cudaEventElapsedTime(&ms, v[i - 1].second, v[i].second));
                if (!v[i].first) continue;  // gap (not counted)
                tot += ms;
                auto it = std::find_if(acc.begin(), acc.end(), [&](auto& x) { return x.first == v[i].first; });
                if (it == acc.end()) acc.push_back({v[i].first, ms}); else it->second += ms;
            }
            std::sort(acc.begin(), acc.end(), [](auto& a, auto& b) { return a.second > b.second; });
            fprintf(stderr, "  prompt %s stream: %.1f ms\n", which ? "expert" : "dense", tot);
            for (auto& x : acc) fprintf(stderr, "    %-34s %8.2f ms\n", x.first.c_str(), x.second);
        }
        double tot_c = 0;
        for (auto& p : pf.pc) { float ms = 0; CK(cudaEventElapsedTime(&ms, p.first, p.second)); tot_c += ms; }
        fprintf(stderr, "  prompt copy stream (sC): %.1f ms (%.2f GB -> %.2f GB/s eff), active experts: %lld / %d (%.1f%%), CPU offload: %lld exps (%lld picks, host wait %.1f ms)\n",
                tot_c, pf.prof_bytes / 1e9, tot_c > 0 ? pf.prof_bytes / 1e6 / tot_c : 0.,
                pf.prof_exps, 28 * NEXP, 100.0 * pf.prof_exps / (28 * NEXP),
                pf.prof_cpu_exps, pf.prof_cpu_picks, pf.prof_cpu_wait_ms);
        pf.prof_exps = 0; pf.prof_cpu_exps = 0; pf.prof_cpu_picks = 0; pf.prof_bytes = 0; pf.prof_cpu_wait_ms = 0;
        pf.pd.clear(); pf.pe.clear(); pf.pc.clear(); pf.evn = 0;
    }

    // tokens toks[0, n) at positions pos0.. (n <= pf.T); slot in 0..max_slots-1.
    // Returns next greedy token if compute_logits == true, else 0.
    int pf_call_slot(int slot, const int* toks, int n, int pos0, bool compute_logits, bool claim_mtp, int next_tok_hint) {
        Pf& f = pf;
        slot = std::max(0, std::min(max_slots - 1, slot));
        const size_t s_off = (size_t)slot * GH * GV * GK;
        const size_t c_off = (size_t)slot * 3 * GCONV;
        const size_t kv_off = (size_t)slot * o.max_ctx;

        const int nch = (n + f.SB - 1) / f.SB, nat = (n + f.SA - 1) / f.SA;
        std::vector<DParams> dv(1 + nch + nat);
        memset(dv.data(), 0, dv.size() * sizeof(DParams));
        dv[0].pos = pos0; dv[0].ntok = n;
        for (int c = 0; c < nch; c++) { dv[1 + c].pos = pos0 + c * f.SB; dv[1 + c].ntok = std::min(f.SB, n - c * f.SB); }
        for (int a = 0; a < nat; a++) { dv[1 + nch + a].pos = pos0 + a * f.SA; dv[1 + nch + a].ntok = std::min(f.SA, n - a * f.SA); }
        for (auto& d : dv) for (int i = 0; i < MAXT; i++) d.nxt[i] = -1;
        CK(cudaMemcpy(f.dps, dv.data(), dv.size() * sizeof(DParams), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(f.toks, toks, (size_t)n * 4, cudaMemcpyHostToDevice));
        const bool do_mtp = mtp_on && slot == 0 && claim_mtp && (next_tok_hint >= 0 || n > 1);
        if (do_mtp) {
            std::vector<int> nxt_vec(n);
            for (int i = 0; i < n - 1; i++) nxt_vec[i] = toks[i + 1];
            nxt_vec[n - 1] = (next_tok_hint >= 0) ? next_tok_hint : toks[n - 1];
            CK(cudaMemcpy(f.nxt, nxt_vec.data(), (size_t)n * 4, cudaMemcpyHostToDevice));
        }
        const DParams* D0 = f.dps;
        auto DC = [&](int c) { return (const DParams*)f.dps + 1 + c; };
        auto DA = [&](int a) { return (const DParams*)f.dps + 1 + nch + a; };
        uint16_t* embd;
        CK(cudaHostGetDevicePointer((void**)&embd, emb_host, 0));
        cudaStream_t sD = f.sD;
        pf_mark(f.pd, nullptr, sD);
        k_pf_embed<<<n, 256, 0, sD>>>(embd, f.toks, f.X);
        f.kC = f.kE = 0;
        f.prof_exps = f.prof_cpu_exps = f.prof_cpu_picks = f.prof_bytes = 0;
        f.prof_cpu_wait_ms = 0;
        const float *pu0 = nullptr, *pu1 = nullptr, *pret = nullptr, *pwr = nullptr;
        for (size_t bi = 0; bi < B.size(); bi++) {
            Block& b = B[bi];
            WR w = wr_none();
            if (pu0) wr_set_write(w, pu0, pu1, pret, pwr);
            wr_add_read(w, b.ar, b.attn_norm, f.xa, b.mixer == MIX_MQA ? f.xaq : nullptr);
            if (b.ffn == FFN_MOE) wr_add_read(w, b.sr, b.sc_norm, f.sc, nullptr);
            k_wr<<<n, 1024, 0, sD>>>(f.X, D0, w);
            pf_mark(f.pd, "wr (write + reads)", sD);
            if (b.ffn == FFN_MOE) {
                gemm_c(sD, b.rl_w, 1280, DIM, f.sc, DIM, f.rl, 1280, n);
                k_route<<<std::min(n, 1024), 512, 0, sD>>>(f.rl, b.rbias, 3.16f, f.ids, f.w, f.lat, nullptr, TOPK, o.quant, D0);
                CK(cudaMemcpyAsync(f.hids, f.ids, (size_t)n * TOPK * 4, cudaMemcpyDeviceToHost, sD));
                if (f.s1 || o.pf_cpu_mb > 0) CK(cudaMemcpyAsync(f.hlat, f.lat, (size_t)n * LAT * 4, cudaMemcpyDeviceToHost, sD));
                CK(cudaEventRecord(f.evR, sD));
                (void)cudaStreamQuery(sD);
                pf_mark(f.pd, "router + route", sD);
                pf_experts_start(b.moe, n);
            }
            if (b.mixer == MIX_GDP) {
                float* bS = b.S + s_off;
                float* bC = b.conv + c_off;
                for (int c = 0; c < nch; c++) {
                    const int cnt = std::min(f.SB, n - c * f.SB);
                    const size_t off = (size_t)c * f.SB;
                    gemm_c(sD, b.gdp_in, GPROJ, DIM, f.xa + off * DIM, DIM, f.proj[0], GPROJ, cnt);
                    k_pf_gdp_prep<<<dim3(GH, cnt), 256, 0, sD>>>(f.proj[0], b.conv_w, bC, b.A_log, b.dt_bias, f.proj[1], cnt);
                    k_pf_gdp_conv_upd<<<(GCONV + 255) / 256, 256, 0, sD>>>(f.proj[0], bC, cnt);
                    k_pf_gdp_scan<<<dim3(GH, 4), 256, 0, sD>>>(f.proj[1], bS, f.gy + off * GGATE, cnt);
                    k_pf_gdp_norm<<<dim3(GH, cnt), 64, 0, sD>>>(f.proj[0], b.o_norm, f.gy + off * GGATE, cnt);
                }
                gemm_c(sD, b.gdp_wo, DIM, GGATE, f.gy, GGATE, f.mixo, DIM, n);
                pf_mark(f.pd, "gdp mixer (in-proj, scan, out)", sD);
            } else {
                for (int c = 0; c < nch; c++) {
                    const int cnt = std::min(f.SB, n - c * f.SB);
                    const size_t off = (size_t)c * f.SB;
                    const int chunk_pos0 = pos0 + c * f.SB;
                    gemm_8(sD, b.qkv_w, b.qkv_s, QKV, DIM, f.xaq + off * DIM, DIM, f.qkv, QKV, cnt);
                    gemm_c(sD, b.idx_wk, IDXD, DIM, f.xa + off * DIM, DIM, f.ikraw, IDXD, cnt);
                    if (o.quant) {
                        uint8_t* Kq = b.Kc_q + kv_off * HD; uint8_t* Ks = b.Kc_s + kv_off * 2;
                        uint8_t* Vq = b.Vc_q + kv_off * HD; uint8_t* Vs = b.Vc_s + kv_off * 2;
                        uint8_t* IKq = b.IKc_q + kv_off * IDXD; uint8_t* IKs = b.IKc_s + kv_off;
                        k_mqa_prep_fp8<<<cnt, 256, 0, sD>>>(f.qkv, f.ikraw, b.idx_kn_w, b.idx_kn_b, Kq, Ks, Vq, Vs, IKq, IKs, DC(c));
                        if (o.dense_attn || chunk_pos0 + cnt <= DSA_TOPK) {
                            k_pf_mqa_attn_fp8<<<(cnt + 1) / 2, 256, 0, sD>>>(f.qkv, Kq, Ks, Vq, Vs, f.attq, chunk_pos0, cnt);
                        } else {
                            float* pf_qn = f.proj[0];
                            float* pf_iq = pf_qn + (size_t)f.SB * DIM;
                            float* pf_iw = pf_iq + (size_t)f.SB * DSA_NH * IDXD;
                            int* pf_sel = (int*)(pf_iw + (size_t)f.SB * DSA_NH);
                            int* pf_nsel = pf_sel + (size_t)f.SB * DSA_TOPK;
                            float* pf_scores = f.proj[1];
                            const size_t sc_cap_floats = (size_t)f.SB * GPROJ;
                            k_pf_dsa_qprep<<<cnt, 1024, 0, sD>>>(f.xa + off * DIM, b.idx_qn_w, b.idx_qn_b, b.idx_wp, pf_qn, pf_iw, chunk_pos0, DSA_TOPK);
                            gemm_8(sD, b.idx_wqb_w, b.idx_wqb_s, DSA_NH * IDXD, DIM, pf_qn, DIM, pf_iq, DSA_NH * IDXD, cnt);
                            k_pf_dsa_qfp8<<<dim3(DSA_NH, cnt), 32, 0, sD>>>(pf_iq, chunk_pos0, DSA_TOPK);
                            const int max_tile = std::max(1, std::min(32, (int)(sc_cap_floats / (size_t)std::max(1, chunk_pos0 + cnt))));
                            for (int t0 = 0; t0 < cnt; t0 += max_tile) {
                                const int tc = std::min(max_tile, cnt - t0);
                                const int max_n = chunk_pos0 + t0 + tc;
                                k_pf_dsa_score<<<dim3((max_n + 31) / 32, (tc + 3) / 4), 256, 0, sD>>>(
                                    pf_iq + (size_t)t0 * DSA_NH * IDXD, pf_iw + (size_t)t0 * DSA_NH,
                                    IKq, IKs, pf_scores, max_n, chunk_pos0 + t0, tc, DSA_TOPK);
                                k_pf_dsa_topk<<<tc, 1024, 0, sD>>>(
                                    pf_scores, pf_sel + (size_t)t0 * DSA_TOPK, pf_nsel + t0, max_n, chunk_pos0 + t0, DSA_TOPK);
                            }
                            k_pf_mqa_attn_fp8_sel<<<cnt, 128, 0, sD>>>(
                                f.qkv, Kq, Ks, Vq, Vs, pf_sel, pf_nsel, f.attq, chunk_pos0);
                        }
                    } else {
                        float* Kf = b.Kc + kv_off * HD; float* Vf = b.Vc + kv_off * HD; float* IKf = b.IKc + kv_off * IDXD;
                        k_mqa_prep<<<cnt, 256, 0, sD>>>(f.qkv, f.ikraw, b.idx_kn_w, b.idx_kn_b, Kf, Vf, IKf, o.quant, DC(c));
                        for (int a0 = 0; a0 < cnt; a0 += f.SA) {
                            const int ca = std::min(f.SA, cnt - a0), ai = (c * f.SB + a0) / f.SA;
                            const int nck = (chunk_pos0 + a0 + ca + ACH - 1) / ACH;
                            k_mqa_attn<<<dim3(nck, ca), 256, 0, sD>>>(f.qkv + (size_t)a0 * QKV, Kf, Vf, f.pm, f.pl, f.po, maxch, DA(ai));
                            k_mqa_combine<<<ca, 256, 0, sD>>>(f.pm, f.pl, f.po, f.attq + (size_t)a0 * NQH * HD, maxch, o.quant, DA(ai));
                        }
                    }
                    gemm_8(sD, b.wo_w, b.wo_s, DIM, NQH * HD, f.attq, NQH * HD, f.mixo + off * DIM, DIM, cnt);
                }
                pf_mark(f.pd, "mqa mixer", sD);
            }
            if (b.ffn == FFN_NONE) { pu0 = f.mixo; pu1 = nullptr; pret = b.aret; pwr = b.awr; continue; }
            WR w2 = wr_none();
            wr_set_write(w2, f.mixo, nullptr, b.aret, b.awr);
            wr_add_read(w2, b.fr, b.ffn_norm, f.xa, f.xaq);
            k_wr<<<n, 1024, 0, sD>>>(f.X, D0, w2);
            pf_mark(f.pd, "wr (write + reads)", sD);
            const bool dense = b.ffn == FFN_DENSE;
            const int H = dense ? FHID : SHID;
            for (int c = 0; c < nch; c++) {
                const int cnt = std::min(f.SB, n - c * f.SB);
                const size_t off = (size_t)c * f.SB;
                gemm_8(sD, dense ? b.f1_w : b.sh1_w, dense ? b.f1_s : b.sh1_s, H, DIM, f.xaq + off * DIM, DIM, f.shh, H, cnt);
                k_pf_act<<<(cnt * H + 255) / 256, 256, 0, sD>>>(f.shh, H, H, cnt, o.quant);
                gemm_8(sD, dense ? b.f2_w : b.sh2_w, dense ? b.f2_s : b.sh2_s, DIM, H, f.shh, H, f.mixo + off * DIM, DIM, cnt);
            }
            pf_mark(f.pd, dense ? "dense ffn" : "shared expert", sD);
            if (dense) { pu0 = f.mixo; pu1 = nullptr; }
            else {
                (void)cudaStreamQuery(sD);
                pf_experts_combine();
                CK(cudaStreamWaitEvent(sD, f.evX, 0));
                pf_mark(f.pd, "wait for the routed experts", sD);
                k_pf_rms<<<n, 256, 0, sD>>>(f.routed, b.rnorm, f.rn, LAT);
                gemm_c(sD, b.up_w, DIM, LAT, f.rn, LAT, f.sc, DIM, n);
                pf_mark(f.pd, "latent up", sD);
                pu0 = f.sc; pu1 = f.mixo;
            }
            pret = b.fret; pwr = b.fwr;
        }
        WR w = wr_none();
        wr_set_write(w, pu0, pu1, pret, pwr);
        wr_add_read(w, rd_f, final_norm, f.xa, nullptr);
        k_wr<<<n, 1024, 0, sD>>>(f.X, D0, w);
        int out_tok = 0;
        if (compute_logits) {
            gemm_c(sD, head, VOCAB, DIM, f.xa + (size_t)(n - 1) * DIM, DIM, logits, VOCAB, 1);
            k_argmax<<<1, 1024, 0, sD>>>(logits, VOCAB, amax, D0);
            CK(cudaMemcpyAsync(hout, amax, 4, cudaMemcpyDeviceToHost, sD));
        }
        if (do_mtp && next_tok_hint >= 0) {
            k_pf_mtp_in<<<n, 1024, 0, sD>>>(embd, f.nxt, f.xa, M.ne, M.nh, f.z, o.quant);
            gemm_8(sD, M.lin_w, M.lin_s, DIM, 2 * DIM, f.z, 2 * DIM, f.mixo, DIM, n);
            k_rmsq<<<n, 1024, 0, sD>>>(f.mixo, nullptr, nullptr, nullptr, M.attn_norm, f.xa, f.xaq, o.quant, D0);
            for (int c = 0; c < nch; c++) {
                const int cnt = std::min(f.SB, n - c * f.SB);
                const size_t off = (size_t)c * f.SB;
                gemm_8(sD, M.qkv_w + (size_t)NQH * HD * DIM, M.qkv_s + (size_t)NQH * HD * DIM / 32, 2 * HD, DIM,
                       f.xaq + off * DIM, DIM, f.qkv + NQH * HD, QKV, cnt);
                gemm_c(sD, M.idx_wk, IDXD, DIM, f.xa + off * DIM, DIM, f.ikraw, IDXD, cnt);
                if (o.quant)
                    k_mqa_prep_bf16<<<cnt, 256, 0, sD>>>(f.qkv, f.ikraw, M.idx_kn_w, M.idx_kn_b, M.Kc_bf, M.Vc_bf, M.IKc_q, M.IKc_s, DC(c));
                else
                    k_mqa_prep<<<cnt, 256, 0, sD>>>(f.qkv, f.ikraw, M.idx_kn_w, M.idx_kn_b, M.Kc, M.Vc, M.IKc, 0, DC(c));
            }
        }
        pf_mark(f.pd, "readout + mtp cache", sD);
        CK(cudaGetLastError());
        CK(cudaStreamSynchronize(sD));
        CK(cudaStreamSynchronize(f.sE));
        CK(cudaStreamSynchronize(f.sC));
        CK(cudaStreamSynchronize(f.sG));
        if (f.s1) { CK(cudaSetDevice(1)); CK(cudaStreamSynchronize(f.s1)); CK(cudaGetLastError()); CK(cudaSetDevice(0)); }
        pf_report();
        if (compute_logits) out_tok = hout[0];
        return out_tok;
    }

    void pf_call(const int* toks, int n, int pos0) {
        pf_call_slot(0, toks, n, pos0, false, true, toks[n]);
    }

    // Lockstep heterogeneous continuous-batching decode for B = 1..64 independent slots & positions!
    void decode_batch_impl(const int* slots_in, const int* toks_in, const int* pos_in, int B_in, int* out_toks) {
        if (!slots_in || !toks_in || !pos_in || !out_toks || B_in <= 0) return;
        const int nB = std::min(B_in, M5_MAX_BATCH);
        if (!pf.ok) {
            // Fallback when hot batched path is disabled: step slot 0 directly if single slot
            for (int i = 0; i < nB; i++) out_toks[i] = -1;
            if (nB == 1 && slots_in[0] == 0) {
                StepOut so{};
                step(toks_in, 1, pos_in[0], &so, nullptr, 0);
                out_toks[0] = so.argmax[0];
            }
            return;
        }
        Pf& f = pf;
        h_bp->B = nB;
        int max_pos = 0;
        for (int b = 0; b < nB; b++) {
            h_bp->slots[b] = std::max(0, std::min(max_slots - 1, slots_in[b]));
            h_bp->positions[b] = pos_in[b];
            max_pos = std::max(max_pos, pos_in[b]);
        }
        DParams dv[2];
        memset(dv, 0, sizeof dv);
        dv[0].pos = 0; dv[0].ntok = nB;
        dv[1].pos = 0; dv[1].ntok = MAXT;
        CK(cudaSetDevice(0));
        CK(cudaMemcpyAsync(d_bp, h_bp, sizeof(M5BatchParams), cudaMemcpyHostToDevice, f.sD));
        CK(cudaMemcpyAsync(f.dps, dv, sizeof dv, cudaMemcpyHostToDevice, f.sD));
        CK(cudaMemcpyAsync(f.toks, toks_in, (size_t)nB * 4, cudaMemcpyHostToDevice, f.sD));
        const DParams* D0 = f.dps;
        uint16_t* embd;
        CK(cudaHostGetDevicePointer((void**)&embd, emb_host, 0));
        cudaStream_t sD = f.sD;
        k_pf_embed<<<nB, 256, 0, sD>>>(embd, f.toks, f.X);
        f.kC = f.kE = 0;
        const float *pu0 = nullptr, *pu1 = nullptr, *pret = nullptr, *pwr = nullptr;

        for (size_t bi = 0; bi < B.size(); bi++) {
            Block& b = B[bi];
            WR w = wr_none();
            if (pu0) wr_set_write(w, pu0, pu1, pret, pwr);
            wr_add_read(w, b.ar, b.attn_norm, f.xa, b.mixer == MIX_MQA ? f.xaq : nullptr);
            if (b.ffn == FFN_MOE) wr_add_read(w, b.sr, b.sc_norm, f.sc, nullptr);
            k_wr<<<nB, 1024, 0, sD>>>(f.X, D0, w);
            if (b.ffn == FFN_MOE) {
                gemm_c(sD, b.rl_w, 1280, DIM, f.sc, DIM, f.rl, 1280, nB);
                k_route<<<std::min(nB, 1024), 512, 0, sD>>>(f.rl, b.rbias, 3.16f, f.ids, f.w, f.lat, nullptr, TOPK, o.quant, D0);
                CK(cudaMemcpyAsync(f.hids, f.ids, (size_t)nB * TOPK * 4, cudaMemcpyDeviceToHost, sD));
                if (f.s1 || o.pf_cpu_mb > 0) CK(cudaMemcpyAsync(f.hlat, f.lat, (size_t)nB * LAT * 4, cudaMemcpyDeviceToHost, sD));
                CK(cudaEventRecord(f.evR, sD));
                (void)cudaStreamQuery(sD);
                pf_experts_start(b.moe, nB);
            }
            if (b.mixer == MIX_GDP) {
                gemm_c(sD, b.gdp_in, GPROJ, DIM, f.xa, DIM, f.proj[0], GPROJ, nB);
                k_m5_gdp_batch<<<dim3(GH, nB), 256, 0, sD>>>(f.proj[0], b.conv_w, b.conv, b.A_log, b.dt_bias, b.o_norm, b.S, f.gy, d_bp);
                gemm_c(sD, b.gdp_wo, DIM, GGATE, f.gy, GGATE, f.mixo, DIM, nB);
            } else {
                gemm_8(sD, b.qkv_w, b.qkv_s, QKV, DIM, f.xaq, DIM, f.qkv, QKV, nB);
                gemm_c(sD, b.idx_wk, IDXD, DIM, f.xa, DIM, f.ikraw, IDXD, nB);
                if (o.quant) {
                    k_m5_mqa_prep_fp8_batch<<<nB, 256, 0, sD>>>(
                        f.qkv, f.ikraw, b.idx_kn_w, b.idx_kn_b, b.Kc_q, b.Kc_s, b.Vc_q, b.Vc_s, b.IKc_q, b.IKc_s, o.max_ctx, d_bp);
                    if (o.dense_attn || max_pos + 1 <= DSA_TOPK) {
                        k_m5_mqa_attn_fp8_batch<<<nB, 128, 0, sD>>>(
                            f.qkv, b.Kc_q, b.Kc_s, b.Vc_q, b.Vc_s, nullptr, nullptr, f.attq, o.max_ctx, d_bp);
                    } else {
                        float* pf_qn = f.proj[0];
                        float* pf_iq = pf_qn + (size_t)nB * DIM;
                        float* pf_iw = pf_iq + (size_t)nB * DSA_NH * IDXD;
                        int* pf_sel = (int*)(pf_iw + (size_t)nB * DSA_NH);
                        int* pf_nsel = pf_sel + (size_t)nB * DSA_TOPK;
                        float* pf_scores = f.proj[1];
                        const size_t sc_cap_floats = (size_t)f.SB * GPROJ;
                        const int max_n = max_pos + 1;
                        k_m5_dsa_qprep_batch<<<nB, 1024, 0, sD>>>(f.xa, b.idx_qn_w, b.idx_qn_b, b.idx_wp, pf_qn, pf_iw, DSA_TOPK, d_bp);
                        gemm_8(sD, b.idx_wqb_w, b.idx_wqb_s, DSA_NH * IDXD, DIM, pf_qn, DIM, pf_iq, DSA_NH * IDXD, nB);
                        k_m5_dsa_qfp8_batch<<<dim3(DSA_NH, nB), 32, 0, sD>>>(pf_iq, DSA_TOPK, d_bp);
                        const int max_tile = std::max(1, std::min(nB, (int)(sc_cap_floats / (size_t)std::max(1, max_n))));
                        for (int b0 = 0; b0 < nB; b0 += max_tile) {
                            const int tc = std::min(max_tile, nB - b0);
                            k_m5_dsa_score_batch<<<dim3((max_n + 31) / 32, tc), 256, 0, sD>>>(
                                pf_iq, pf_iw, b.IKc_q, b.IKc_s, pf_scores, max_n, o.max_ctx, DSA_TOPK, b0, d_bp);
                            k_m5_dsa_topk_batch<<<tc, 1024, 0, sD>>>(
                                pf_scores, pf_sel, pf_nsel, max_n, DSA_TOPK, b0, d_bp);
                        }
                        k_m5_mqa_attn_fp8_batch<<<nB, 128, 0, sD>>>(
                            f.qkv, b.Kc_q, b.Kc_s, b.Vc_q, b.Vc_s, pf_sel, pf_nsel, f.attq, o.max_ctx, d_bp);
                    }
                } else {
                    k_m5_mqa_prep_f32_batch<<<nB, 256, 0, sD>>>(
                        f.qkv, f.ikraw, b.idx_kn_w, b.idx_kn_b, b.Kc, b.Vc, b.IKc, o.max_ctx, d_bp);
                    k_m5_mqa_attn_f32_batch<<<nB, 256, 0, sD>>>(f.qkv, b.Kc, b.Vc, f.attq, o.max_ctx, d_bp);
                }
                gemm_8(sD, b.wo_w, b.wo_s, DIM, NQH * HD, f.attq, NQH * HD, f.mixo, DIM, nB);
            }
            if (b.ffn == FFN_NONE) { pu0 = f.mixo; pu1 = nullptr; pret = b.aret; pwr = b.awr; continue; }
            WR w2 = wr_none();
            wr_set_write(w2, f.mixo, nullptr, b.aret, b.awr);
            wr_add_read(w2, b.fr, b.ffn_norm, f.xa, f.xaq);
            k_wr<<<nB, 1024, 0, sD>>>(f.X, D0, w2);
            const bool dense = b.ffn == FFN_DENSE;
            const int H = dense ? FHID : SHID;
            gemm_8(sD, dense ? b.f1_w : b.sh1_w, dense ? b.f1_s : b.sh1_s, H, DIM, f.xaq, DIM, f.shh, H, nB);
            k_pf_act<<<(nB * H + 255) / 256, 256, 0, sD>>>(f.shh, H, H, nB, o.quant);
            gemm_8(sD, dense ? b.f2_w : b.sh2_w, dense ? b.f2_s : b.sh2_s, DIM, H, f.shh, H, f.mixo, DIM, nB);
            if (dense) { pu0 = f.mixo; pu1 = nullptr; }
            else {
                (void)cudaStreamQuery(sD);
                pf_experts_combine();
                CK(cudaStreamWaitEvent(sD, f.evX, 0));
                k_pf_rms<<<nB, 256, 0, sD>>>(f.routed, b.rnorm, f.rn, LAT);
                gemm_c(sD, b.up_w, DIM, LAT, f.rn, LAT, f.sc, DIM, nB);
                pu0 = f.sc; pu1 = f.mixo;
            }
            pret = b.fret; pwr = b.fwr;
        }

        // Final readout -> f.xa[0..nB-1][DIM]
        WR w = wr_none();
        wr_set_write(w, pu0, pu1, pret, pwr);
        wr_add_read(w, rd_f, final_norm, f.xa, nullptr);
        k_wr<<<nB, 1024, 0, sD>>>(f.X, D0, w);

        // Chunked LM head + greedy argmax in slices of MAXT (reuses existing logits[MAXT * VOCAB]!)
        for (int off = 0; off < nB; off += MAXT) {
            const int cn = std::min(MAXT, nB - off);
            gemm_c(sD, head, VOCAB, DIM, f.xa + (size_t)off * DIM, DIM, logits, VOCAB, cn);
            k_argmax<<<cn, 1024, 0, sD>>>(logits, VOCAB, amax, f.dps + 1);
            CK(cudaMemcpyAsync(hout, amax, (size_t)cn * 4, cudaMemcpyDeviceToHost, sD));
            CK(cudaStreamSynchronize(sD));
            for (int r = 0; r < cn; r++) out_toks[off + r] = hout[r];
        }
        CK(cudaStreamSynchronize(f.sE));
        CK(cudaStreamSynchronize(f.sC));
        CK(cudaStreamSynchronize(f.sG));
        if (f.s1) { CK(cudaSetDevice(1)); CK(cudaStreamSynchronize(f.s1)); CK(cudaSetDevice(0)); }
    }

    // kernel throughput of the batched path on synthetic inputs (weights: whatever the ring and matrices hold)
    void pf_bench() {
        Pf& f = pf;
        if (!f.ok) { fprintf(stderr, "m5: no batched path\n"); return; }
        cudaStream_t s = f.sD;
        cudaEvent_t a, b;
        CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
        auto timeit = [&](const char* name, double fma, int reps, const std::function<void()>& fn) {
            fn();
            CK(cudaEventRecord(a, s));
            for (int r = 0; r < reps; r++) fn();
            CK(cudaEventRecord(b, s));
            CK(cudaEventSynchronize(b));
            CK(cudaGetLastError());
            float ms;
            CK(cudaEventElapsedTime(&ms, a, b));
            ms /= reps;
            fprintf(stderr, "  %-44s %8.3f ms  %6.2f TFMA/s\n", name, ms, fma / ms / 1e9);
        };
        const int T = f.T;
        std::vector<float> rnd((size_t)T * DIM);
        std::mt19937 rng(3);
        std::normal_distribution<float> nd;
        for (auto& v : rnd) v = nd(rng);
        CK(cudaMemcpy(f.xa, rnd.data(), rnd.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(f.xaq, rnd.data(), rnd.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(f.lat, rnd.data(), (size_t)T * LAT * 4, cudaMemcpyHostToDevice));
        // initialize f.dps + 1 for k_gdp scan (ntok = SB)
        DParams dv[2];
        memset(dv, 0, sizeof dv);
        dv[0].ntok = T; dv[1].ntok = f.SB;
        CK(cudaMemcpy(f.dps, dv, sizeof dv, cudaMemcpyHostToDevice));
        Block* g = nullptr; Block* d = nullptr; Block* m = nullptr;
        for (auto& bk : B) {
            if (!g && bk.mixer == MIX_GDP) g = &bk;
            if (!d && bk.ffn == FFN_DENSE) d = &bk;
            if (!m && bk.ffn == FFN_MOE) m = &bk;
        }
        // Warm up GPU clocks out of P8 idle before timing
        for (int w = 0; w < 8; w++) gemm_c(s, g->gdp_in, GPROJ, DIM, f.xa, DIM, f.proj[0], GPROJ, f.SB);
        CK(cudaStreamSynchronize(s));
        timeit("gemm c12 gdp_in 18528x3072 x SB(256)", (double)GPROJ * DIM * f.SB, 5, [&] { gemm_c(s, g->gdp_in, GPROJ, DIM, f.xa, DIM, f.proj[0], GPROJ, f.SB); });
        timeit("gemm c12 gdp_wo 3072x1536 x T(2048)", (double)DIM * GGATE * T, 5, [&] { gemm_c(s, g->gdp_wo, DIM, GGATE, f.gy, GGATE, f.mixo, DIM, T); });
        timeit("gemm fp8 ffn up 12288x3072 x SB(256)", (double)FHID * DIM * f.SB, 5, [&] { gemm_8(s, d->f1_w, d->f1_s, FHID, DIM, f.xaq, DIM, f.shh, FHID, f.SB); });
        timeit("gemm fp8 sh up 4096x3072 x SB(256)", (double)SHID * DIM * f.SB, 5, [&] { gemm_8(s, m->sh1_w, m->sh1_s, SHID, DIM, f.xaq, DIM, f.shh, SHID, f.SB); });
        timeit("gdp parallel scan, SB(256) tokens", 0, 5, [&] {
            k_pf_gdp_prep<<<dim3(GH, f.SB), 256, 0, s>>>(f.proj[0], g->conv_w, g->conv, g->A_log, g->dt_bias, f.proj[1], f.SB);
            k_pf_gdp_conv_upd<<<(GCONV + 255) / 256, 256, 0, s>>>(f.proj[0], g->conv, f.SB);
            k_pf_gdp_scan<<<dim3(GH, 4), 256, 0, s>>>(f.proj[1], g->S, f.gy, f.SB);
            k_pf_gdp_norm<<<dim3(GH, f.SB), 64, 0, s>>>(f.proj[0], g->o_norm, f.gy, f.SB);
        });
        // Copy real experts into slot 0 (dn) and slot 1 (up) of the ring so k_pf_up_tc / k_pf_down_tc run on realistic data
        for (int e = 0; e < f.CE; e++) {
            CK(cudaMemcpy(pf_ring_dn(0) + (size_t)e * EX_DN, hdn[0][e], EX_DN, cudaMemcpyHostToDevice));
            if (f.hs0[e] >= 0) CK(cudaMemcpy(pf_ring_dn(1) + (size_t)e * EX_UP, pool0 + (size_t)f.hs0[e] * EX_UP, EX_UP, cudaMemcpyDeviceToDevice));
            else if (hup[0][e]) CK(cudaMemcpy(pf_ring_dn(1) + (size_t)e * EX_UP, hup[0][e], EX_UP, cudaMemcpyHostToDevice));
            else CK(cudaMemcpy(pf_ring_dn(1) + (size_t)e * EX_UP, pool0, EX_UP, cudaMemcpyDeviceToDevice));
        }
        // experts: tiles over the ring's CE experts, picks of random tokens
        std::vector<int> lst((size_t)T * TOPK);
        for (size_t i = 0; i < lst.size(); i++) lst[i] = (int)((i * 7919) % lst.size());
        CK(cudaMemcpy(f.list, lst.data(), lst.size() * 4, cudaMemcpyHostToDevice));
        for (int npk : {64, 32, 16, 8}) {
            if (!o.quant && npk > PF_TT) continue;
            const bool u64 = o.quant && npk > 32;
            const int nt = std::min(f.CAP / npk, f.maxtiles);
            std::vector<PfTile> tl(nt);
            for (int i = 0; i < nt; i++) {
                const int e = i % f.CE;
                tl[i].up = pf_ring_dn(1) + (size_t)e * EX_UP; tl[i].dn = pf_ring_dn(0) + (size_t)e * EX_DN;
                tl[i].start = i * npk; tl[i].n = npk; tl[i].row = i * npk; tl[i].pad = 0;
            }
            CK(cudaMemcpy(f.tiles, tl.data(), nt * sizeof(PfTile), cudaMemcpyHostToDevice));
            const double fm = (double)nt * npk * HID * LAT;
            char n1[64], n2[64];
            snprintf(n1, sizeof n1, "expert up, %d tiles of %d picks%s", nt, npk, u64 ? " (tc64)" : "");
            snprintf(n2, sizeof n2, "expert down, %d tiles of %d picks%s", nt, npk, u64 ? " (tc64)" : "");
            timeit(n1, fm, 5, [&] { if (o.quant) pf_launch_up<uint16_t>(s, f.tiles, nt, f.list, f.lat, f.h, u64); else pf_launch_up<float>(s, f.tiles, nt, f.list, f.lat, f.h); });
            timeit(n2, fm, 5, [&] { if (o.quant) pf_launch_down<uint16_t>(s, f.tiles, nt, f.list, f.h, f.z, u64); else pf_launch_down<float>(s, f.tiles, nt, f.list, f.h, f.z); });
        }
        // Standalone H2D bandwidth from pinned RAM (hdn) into ring
        {
            const int nl = 4;
            const double bytes = (double)nl * NEXP * EX_DN;
            CK(cudaEventRecord(a, f.sC));
            for (int l = 0; l < nl; l++)
                for (int i = 0; i < NEXP; i += f.CE) {
                    const int cnt = std::min(f.CE, NEXP - i);
                    const int sl = (i / f.CE) % f.RC;
                    for (int k = 0; k < cnt; k++)
                        CK(cudaMemcpyAsync(pf_ring_dn(sl) + (size_t)k * EX_DN, hdn[l][i + k], EX_DN, cudaMemcpyHostToDevice, f.sC));
                }
            CK(cudaEventRecord(b, f.sC)); CK(cudaEventSynchronize(b));
            float ms = 0; CK(cudaEventElapsedTime(&ms, a, b));
            fprintf(stderr, "  %-44s %8.3f ms  %6.2f GB/s\n", "H2D standalone (4 layers hdn, 1.67MB calls)", ms, bytes / ms / 1e6);
        }
        CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
    }

    void prefill(const int* toks, int n, int pos) {
        const double t0 = now_s();
        for (int i = 0; i < n;) {
            const int m = std::min(n - i, pf.T);
            pf_call(toks + i, m, pos + i);
            i += m;
        }
        pf.t_last = now_s() - t0;
    }

    void step(const int* toks, int n, int pos, StepOut* out, const int* nxt, int flags) {
        if (n < 1 || n > MAXT) { fprintf(stderr, "m5: step expects 1..%d tokens (got %d)\n", MAXT, n); exit(1); }
        if (pos + n > o.max_ctx) { fprintf(stderr, "m5: context full (%d)\n", o.max_ctx); exit(1); }
        for (int i = 0; i < n; i++) hp->tok[i] = toks[i];
        for (int i = 0; i < MAXT; i++) hp->nxt[i] = nxt && i < n ? nxt[i] : -1;
        hp->flags = flags;
        hp->pos = pos;
        hp->ntok = n;
        hp->pad = 0;
        hp->step = step_no++;
        if (g1n[n]) {
            CK(cudaSetDevice(1));
            CK(cudaGraphLaunch(g1n[n], s1));
            CK(cudaSetDevice(0));
        }
        CK(cudaGraphLaunch(g0n[n], s0));
        CK(cudaStreamSynchronize(s0));
        if (g1n[n]) { CK(cudaSetDevice(1)); CK(cudaStreamSynchronize(s1)); CK(cudaSetDevice(0)); }
        for (int i = 0; i < n; i++) {
            out->argmax[i] = hout[i];
            out->draft[i] = mtp_on ? M.sids[hout[MAXT + i]] : -1;
            float pr = 0.f;
            if (mtp_on) memcpy(&pr, hout + 2 * MAXT + i, 4);
            out->draft_prob[i] = pr;
        }
        if (pst) {
            auto& acc = pacc[n];
            const auto& lab = plab[n];
            const unsigned long long* t = pst + n * 1024;
            for (size_t i = 1; i < lab.size(); i++) {
                const double d = (double)t[i] - (double)t[i - 1];
                size_t k = 0;
                while (k < acc.size() && acc[k].first != lab[i]) k++;
                if (k == acc.size()) acc.push_back({lab[i], 0.});
                acc[k].second += d;
            }
            pn[n]++;
        }
        if (stamps) {
            for (auto& b : B)
                if (b.where == EX_CPU) {
                    const unsigned long long* t = stamps + b.moe * 8;
                    if (o.zc_experts) st_up += (double)t[4] - (double)t[0];
                    const double r = (double)t[0], z = o.zc_experts ? (double)t[1] : r, w = (double)t[2], c = (double)t[3];
                    st_acc[b.moe][0] += z - r;
                    st_acc[b.moe][1] += w - r;
                    st_acc[b.moe][2] += z > w ? z - w : 0;
                    st_acc[b.moe][3] += c - w;
                }
            st_n++;
        }
        if (hout[3 * MAXT]) { fprintf(stderr, "m5: an expert worker did not answer within 3 s (step %u)\n", hp->step); exit(1); }
    }

    void mtp_next(int tok, int pos, int src_slot, int* draft_out, float* prob_out) {
        if (!mtp_on || pos >= o.max_ctx) { *draft_out = -1; *prob_out = 0.f; return; }
        hp->nxt[0] = tok;
        hp->pos = pos;
        hp->ntok = 1;
        hp->flags = src_slot;
        hp->pad = 0;
        CK(cudaGraphLaunch(g_mtp_chain, s0));
        CK(cudaStreamSynchronize(s0));
        *draft_out = M.sids[hout[MAXT]];
        float pr = 0.f;
        memcpy(&pr, hout + 2 * MAXT, 4);
        *prob_out = pr;
    }
};

bool Engine::load(const Options& o, std::string* err) {
    p = new Impl;
    return p->load(o, err);
}
void Engine::step(const int* toks, int n, int pos, StepOut* out, const int* nxt, int flags) { p->step(toks, n, pos, out, nxt, flags); }
void Engine::mtp_next(int tok, int pos, int src_slot, int* draft_out, float* prob_out) { p->mtp_next(tok, pos, src_slot, draft_out, prob_out); }
bool Engine::has_mtp() const { return p->mtp_on; }
int Engine::prefill_max() const { return p->pf.ok ? p->pf.T : 0; }
void Engine::prefill(const int* toks, int n, int pos) { p->prefill(toks, n, pos); }
double Engine::prefill_seconds() const { return p->pf.t_last; }
void Engine::prefill_bench() { p->pf_bench(); }
void Engine::set_zc(int zc, int blocks) { p->rebuild(zc, blocks); }
void Engine::reset() {  // clear all slots' recurrent GDP state and conv history
    CK(cudaSetDevice(0));
    for (auto& b : p->B)
        if (b.S) {
            CK(cudaMemsetAsync(b.S, 0, (size_t)p->max_slots * GH * GV * GK * 4, p->s0));
            CK(cudaMemsetAsync(b.conv, 0, (size_t)p->max_slots * 3 * GCONV * 4, p->s0));
        }
    CK(cudaStreamSynchronize(p->s0));
}
void Engine::reset_slot(int slot) {
    slot = std::max(0, std::min(p->max_slots - 1, slot));
    CK(cudaSetDevice(0));
    const size_t s_off = (size_t)slot * GH * GV * GK;
    const size_t c_off = (size_t)slot * 3 * GCONV;
    for (auto& b : p->B)
        if (b.S) {
            CK(cudaMemsetAsync(b.S + s_off, 0, (size_t)GH * GV * GK * 4, p->s0));
            CK(cudaMemsetAsync(b.conv + c_off, 0, (size_t)3 * GCONV * 4, p->s0));
        }
    CK(cudaStreamSynchronize(p->s0));
}
int Engine::max_slots() const { return p ? p->max_slots : 0; }
void Engine::fork_slot(int src_slot, int dst_slot, int n_prefix) {
    if (!p || n_prefix <= 0) return;
    src_slot = std::max(0, std::min(p->max_slots - 1, src_slot));
    dst_slot = std::max(0, std::min(p->max_slots - 1, dst_slot));
    if (src_slot == dst_slot) return;
    const size_t n = (size_t)std::min(n_prefix, p->o.max_ctx);
    const size_t s_elems = (size_t)GH * GV * GK;
    const size_t c_elems = (size_t)3 * GCONV;
    const size_t s_kv = (size_t)src_slot * p->o.max_ctx;
    const size_t d_kv = (size_t)dst_slot * p->o.max_ctx;
    CK(cudaSetDevice(0));
    for (auto& b : p->B) {
        if (b.S) {
            CK(cudaMemcpyAsync(b.S + (size_t)dst_slot * s_elems, b.S + (size_t)src_slot * s_elems, s_elems * 4, cudaMemcpyDeviceToDevice, p->s0));
            CK(cudaMemcpyAsync(b.conv + (size_t)dst_slot * c_elems, b.conv + (size_t)src_slot * c_elems, c_elems * 4, cudaMemcpyDeviceToDevice, p->s0));
        } else if (p->o.quant) {
            CK(cudaMemcpyAsync(b.Kc_q + d_kv * HD, b.Kc_q + s_kv * HD, n * HD, cudaMemcpyDeviceToDevice, p->s0));
            CK(cudaMemcpyAsync(b.Kc_s + d_kv * 2,  b.Kc_s + s_kv * 2,  n * 2,  cudaMemcpyDeviceToDevice, p->s0));
            CK(cudaMemcpyAsync(b.Vc_q + d_kv * HD, b.Vc_q + s_kv * HD, n * HD, cudaMemcpyDeviceToDevice, p->s0));
            CK(cudaMemcpyAsync(b.Vc_s + d_kv * 2,  b.Vc_s + s_kv * 2,  n * 2,  cudaMemcpyDeviceToDevice, p->s0));
            CK(cudaMemcpyAsync(b.IKc_q + d_kv * IDXD, b.IKc_q + s_kv * IDXD, n * IDXD, cudaMemcpyDeviceToDevice, p->s0));
            CK(cudaMemcpyAsync(b.IKc_s + d_kv,        b.IKc_s + s_kv,        n,        cudaMemcpyDeviceToDevice, p->s0));
        } else {
            CK(cudaMemcpyAsync(b.Kc + d_kv * HD, b.Kc + s_kv * HD, n * HD * 4, cudaMemcpyDeviceToDevice, p->s0));
            CK(cudaMemcpyAsync(b.Vc + d_kv * HD, b.Vc + s_kv * HD, n * HD * 4, cudaMemcpyDeviceToDevice, p->s0));
            CK(cudaMemcpyAsync(b.IKc + d_kv * IDXD, b.IKc + s_kv * IDXD, n * IDXD * 4, cudaMemcpyDeviceToDevice, p->s0));
        }
    }
    CK(cudaStreamSynchronize(p->s0));
}
int Engine::prefill_slot(int slot, const int* toks, int n, int pos0, bool compute_logits, bool claim_mtp, int next_tok_hint) {
    if (!p || !toks || n <= 0) return -1;
    if (!p->pf.ok) {
        if (slot == 0) {
            StepOut so{};
            for (int i = 0; i < n; i++) {
                int nx = (i + 1 < n) ? toks[i + 1] : next_tok_hint;
                p->step(&toks[i], 1, pos0 + i, &so, &nx, 0);
            }
            return compute_logits ? so.argmax[0] : 0;
        }
        return -1;
    }
    int nxt = 0;
    for (int i = 0; i < n;) {
        const int m = std::min(n - i, p->pf.T);
        const bool is_last = (i + m == n);
        const int hint = is_last ? next_tok_hint : toks[i + m];
        nxt = p->pf_call_slot(slot, toks + i, m, pos0 + i, compute_logits && is_last, claim_mtp, hint);
        i += m;
    }
    return nxt;
}
void Engine::decode_batch(const int* slots, const int* toks, const int* positions, int B, int* out_toks) {
    p->decode_batch_impl(slots, toks, positions, B, out_toks);
}
void Engine::materialize_rb(int rb_slot) {
    if (rb_slot <= 0 || rb_slot >= MAXT) return;
    CK(cudaSetDevice(0));
    const size_t s_elems = (size_t)GH * GV * GK;
    const size_t c_elems = (size_t)3 * GCONV;
    const size_t s_off = (size_t)(rb_slot - 1) * s_elems;
    const size_t c_off = (size_t)(rb_slot - 1) * c_elems;
    for (auto& b : p->B)
        if (b.S) {
            CK(cudaMemcpyAsync(b.S, b.Ssh + s_off, s_elems * sizeof(float), cudaMemcpyDeviceToDevice, p->s0));
            CK(cudaMemcpyAsync(b.conv, b.convsh + c_off, c_elems * sizeof(float), cudaMemcpyDeviceToDevice, p->s0));
        }
    CK(cudaStreamSynchronize(p->s0));
}
size_t Engine::state_bytes(int pos) const {
    const size_t n = (size_t)std::max(0, std::min(pos, p->o.max_ctx));
    size_t total = 0;
    for (const auto& b : p->B) {
        if (b.S) {
            total += (size_t)GH * GV * GK * sizeof(float);
            total += (size_t)3 * GCONV * sizeof(float);
        } else if (p->o.quant) {
            total += n * (size_t)(HD + 2 + HD + 2 + IDXD + 1);
        } else {
            total += n * (size_t)(HD + HD + IDXD) * sizeof(float);
        }
    }
    if (p->mtp_on) {
        if (p->o.quant)
            total += n * (size_t)(HD * 2 + HD * 2 + IDXD + 1);
        else
            total += n * (size_t)(HD + HD + IDXD) * sizeof(float);
        total += (size_t)MAXT * DIM * sizeof(float);
    }
    return total;
}
void Engine::state_save(uint8_t* dst, int pos) const {
    const size_t n = (size_t)std::max(0, std::min(pos, p->o.max_ctx));
    CK(cudaSetDevice(0));
    size_t off = 0;
    auto grab = [&](const void* src, size_t bytes) {
        if (bytes) {
            CK(cudaMemcpyAsync(dst + off, src, bytes, cudaMemcpyDeviceToHost, p->s0));
            off += bytes;
        }
    };
    const size_t s_bytes = (size_t)GH * GV * GK * sizeof(float);
    const size_t c_bytes = (size_t)3 * GCONV * sizeof(float);
    for (const auto& b : p->B) {
        if (b.S) {
            grab(b.S, s_bytes);
            grab(b.conv, c_bytes);
        } else if (p->o.quant) {
            grab(b.Kc_q, n * HD);
            grab(b.Kc_s, n * 2);
            grab(b.Vc_q, n * HD);
            grab(b.Vc_s, n * 2);
            grab(b.IKc_q, n * IDXD);
            grab(b.IKc_s, n);
        } else {
            grab(b.Kc, n * HD * sizeof(float));
            grab(b.Vc, n * HD * sizeof(float));
            grab(b.IKc, n * IDXD * sizeof(float));
        }
    }
    if (p->mtp_on) {
        if (p->o.quant) {
            grab(p->M.Kc_bf, n * HD * sizeof(uint16_t));
            grab(p->M.Vc_bf, n * HD * sizeof(uint16_t));
            grab(p->M.IKc_q, n * IDXD);
            grab(p->M.IKc_s, n);
        } else {
            grab(p->M.Kc, n * HD * sizeof(float));
            grab(p->M.Vc, n * HD * sizeof(float));
            grab(p->M.IKc, n * IDXD * sizeof(float));
        }
        grab(p->M.h, (size_t)MAXT * DIM * sizeof(float));
    }
    CK(cudaStreamSynchronize(p->s0));
}
void Engine::state_load(const uint8_t* src, int pos) {
    const size_t n = (size_t)std::max(0, std::min(pos, p->o.max_ctx));
    CK(cudaSetDevice(0));
    size_t off = 0;
    auto put = [&](void* dst, size_t bytes) {
        if (bytes) {
            CK(cudaMemcpyAsync(dst, src + off, bytes, cudaMemcpyHostToDevice, p->s0));
            off += bytes;
        }
    };
    const size_t s_bytes = (size_t)GH * GV * GK * sizeof(float);
    const size_t c_bytes = (size_t)3 * GCONV * sizeof(float);
    for (auto& b : p->B) {
        if (b.S) {
            put(b.S, s_bytes);
            put(b.conv, c_bytes);
        } else if (p->o.quant) {
            put(b.Kc_q, n * HD);
            put(b.Kc_s, n * 2);
            put(b.Vc_q, n * HD);
            put(b.Vc_s, n * 2);
            put(b.IKc_q, n * IDXD);
            put(b.IKc_s, n);
        } else {
            put(b.Kc, n * HD * sizeof(float));
            put(b.Vc, n * HD * sizeof(float));
            put(b.IKc, n * IDXD * sizeof(float));
        }
    }
    if (p->mtp_on) {
        if (p->o.quant) {
            put(p->M.Kc_bf, n * HD * sizeof(uint16_t));
            put(p->M.Vc_bf, n * HD * sizeof(uint16_t));
            put(p->M.IKc_q, n * IDXD);
            put(p->M.IKc_s, n);
        } else {
            put(p->M.Kc, n * HD * sizeof(float));
            put(p->M.Vc, n * HD * sizeof(float));
            put(p->M.IKc, n * IDXD * sizeof(float));
        }
        put(p->M.h, (size_t)MAXT * DIM * sizeof(float));
    }
    CK(cudaStreamSynchronize(p->s0));
}
size_t Engine::gdp_state_bytes() const {
    size_t total = 0;
    for (const auto& b : p->B) {
        if (b.S) {
            total += (size_t)GH * GV * GK * sizeof(float);
            total += (size_t)3 * GCONV * sizeof(float);
        }
    }
    if (p->mtp_on) total += (size_t)MAXT * DIM * sizeof(float);
    return total;
}
void Engine::gdp_state_save(uint8_t* dst) const {
    CK(cudaSetDevice(0));
    size_t off = 0;
    auto grab = [&](const void* src, size_t bytes) {
        if (bytes) { CK(cudaMemcpyAsync(dst + off, src, bytes, cudaMemcpyDeviceToHost, p->s0)); off += bytes; }
    };
    const size_t s_bytes = (size_t)GH * GV * GK * sizeof(float);
    const size_t c_bytes = (size_t)3 * GCONV * sizeof(float);
    for (const auto& b : p->B) if (b.S) { grab(b.S, s_bytes); grab(b.conv, c_bytes); }
    if (p->mtp_on) grab(p->M.h, (size_t)MAXT * DIM * sizeof(float));
    CK(cudaStreamSynchronize(p->s0));
}
void Engine::gdp_state_load(const uint8_t* src) {
    CK(cudaSetDevice(0));
    size_t off = 0;
    auto put = [&](void* dst, size_t bytes) {
        if (bytes) { CK(cudaMemcpyAsync(dst, src + off, bytes, cudaMemcpyHostToDevice, p->s0)); off += bytes; }
    };
    const size_t s_bytes = (size_t)GH * GV * GK * sizeof(float);
    const size_t c_bytes = (size_t)3 * GCONV * sizeof(float);
    for (auto& b : p->B) if (b.S) { put(b.S, s_bytes); put(b.conv, c_bytes); }
    if (p->mtp_on) put(p->M.h, (size_t)MAXT * DIM * sizeof(float));
    CK(cudaStreamSynchronize(p->s0));
}
const float* Engine::logits_host(int t) {
    p->lg_host.resize(VOCAB);
    CK(cudaMemcpy(p->lg_host.data(), p->logits + (size_t)t * VOCAB, VOCAB * 4, cudaMemcpyDeviceToHost));
    return p->lg_host.data();
}
void Engine::dump_streams(int t, float* out) {
    for (int i = 0; i < 41; i++)
        CK(cudaMemcpy(out + (size_t)i * 3 * DIM, p->dumpX + ((size_t)i * MAXT + t) * 3 * DIM, 3 * DIM * 4, cudaMemcpyDeviceToHost));
}
void Engine::dump_routes(int t, int* out) {
    for (int i = 0; i < 28; i++) CK(cudaMemcpy(out + i * TOPK, p->dumpR + (i * MAXT + t) * TOPK, TOPK * 4, cudaMemcpyDeviceToHost));
}
void Engine::print_stats(int nsteps) {
    unsigned long long w[28];
    CK(cudaMemcpy(w, p->waitns, sizeof w, cudaMemcpyDeviceToHost));
    CK(cudaMemset(p->waitns, 0, sizeof w));
    double tc = 0, t1 = 0;
    int nc = 0, n1 = 0;
    for (auto& b : p->B) {
        if (b.where == EX_CPU || b.where == EX_HOT) { tc += w[b.moe]; nc++; }
        if (b.where == EX_DEV1) { t1 += w[b.moe]; n1++; }
    }
    int jobs; double busy, idle;
    cpu_stats(&jobs, &busy, &idle, 1);
    fprintf(stderr, "m5 stats over %d steps: GPU 0 waits per step: %.2f ms for %d CPU layers (%.0f us each), %.2f ms for %d GPU 1 layers; "
            "CPU: %d jobs, busy %.0f us per job, idle gap %.0f us\n", nsteps, tc / 1e6 / nsteps, nc, nc ? tc / 1e3 / nsteps / nc : 0.,
            t1 / 1e6 / nsteps, n1, jobs, busy, idle);
    if (p->stamps && p->st_n) {
        double a[4] = {};
        int nl = 0;
        for (auto& b : p->B)
            if (b.where == EX_CPU) { for (int k = 0; k < 4; k++) a[k] += p->st_acc[b.moe][k]; nl++; }
        const double d = 1e3 * p->st_n * nl;
        fprintf(stderr, "  RAM layer average: zero-copy %.0f us (up %.0f), GPU window %.0f us, join stall %.0f us, route->combined after window %.0f us\n",
                a[0] / d, p->st_up / d, a[1] / d, a[2] / d, a[3] / d);
        p->st_up = 0;
        memset(p->st_acc, 0, sizeof p->st_acc);
        p->st_n = 0;
    }
    for (int n = 1; n <= MAXT; n++) {
        if (!p->pn[n]) continue;
        auto v = p->pacc[n];
        std::sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.second > b.second; });
        double tot = 0;
        for (auto& x : v) tot += x.second;
        fprintf(stderr, "  GPU 0 time per step of %d token(s), %d steps: %.2f ms\n", n, p->pn[n], tot / 1e6 / p->pn[n]);
        for (auto& x : v) fprintf(stderr, "    %-30s %7.3f ms\n", x.first.c_str(), x.second / 1e6 / p->pn[n]);
        p->pacc[n].clear();
        p->pn[n] = 0;
    }
    for (auto& b : p->B)
        if (b.where == EX_DEV1) {
            const unsigned long long a = p->slots[b.moe].t_in, z = p->slots[b.moe].t_out;
            fprintf(stderr, "  GPU 1 layer %d: last step request -> reply %.1f us on GPU 1\n", b.moe, (z - a) / 1e3);
        }
}
void Engine::unload() {
    cpu_stop();
    delete p;
    p = nullptr;
}

}  // namespace m5
