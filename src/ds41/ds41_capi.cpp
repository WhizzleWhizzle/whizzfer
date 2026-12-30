// C API DLL wrapper for DeepSeek-V4.1-Flash (Maya-S IQ2_XXS) + DSpark CUDA/AVX2/Dual-NVMe engine (ds41.dll)
// used by server/serve_ds41.py for OpenAI Chat Completions, Whizzle Harness, and Harbor Terminal-Bench 4.1.
#define _CRT_SECURE_NO_WARNINGS
#include "ds41_engine.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

static std::string g_err;

struct DS41Handle {
    ds41::Engine eng;
    ds41::EngineOptions opt;
    int eos_ids[4] = {1, -1, -1, -1}; // <｜end▁of▁sentence｜> = 1
    int n_eos = 1;

    float temperature = 0.0f;
    float top_p = 0.95f;
    int top_k = 0;
    uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
    std::vector<float> scratch_q;
    std::vector<ds41::DistEntry> target_dist;
    std::vector<ds41::DistEntry> res_dist;
    std::vector<ds41::DistEntry> draft_dists[5];

    // Live KV sequence state: KV holds fed_toks[0 .. pos-1], and cur_tok is the sampled/greedy next token NOT yet fed!
    int pos = 0;
    int cur_tok = -1;
    std::vector<int32_t> fed_toks;
};

static inline uint64_t splitmix64_seed(uint32_t seed) {
    uint64_t z = (uint64_t)seed + 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= (z >> 31);
    return z ? z : 0x9e3779b97f4a7c15ULL;
}

static inline bool is_eos(const DS41Handle* h, int tok) {
    for (int i = 0; i < h->n_eos; ++i) if (tok == h->eos_ids[i]) return true;
    return false;
}

static void build_target_dist(DS41Handle* h, int slot_idx, std::vector<ds41::DistEntry>& dist) {
    int V = 0;
    const float* logits = h->eng.fetch_logits_pinned(slot_idx, &V);
    if (!logits || V <= 0) { dist.clear(); return; }
    ds41::build_dist_from_logits(logits, V, h->temperature, h->top_p, h->top_k, dist);
}

static int sample_from_logits(DS41Handle* h, int slot_idx, int greedy_tok) {
    if (h->temperature <= 1e-5f) return greedy_tok;
    build_target_dist(h, slot_idx, h->target_dist);
    return ds41::sample_dist_entries(h->target_dist, h->rng_state, greedy_tok);
}

#ifdef _WIN32
#define DS41_API __declspec(dllexport)
#else
#define DS41_API __attribute__((visibility("default")))
#endif

extern "C" {

DS41_API int ds41_version() { return 1; }
DS41_API const char* ds41_last_error() { return g_err.c_str(); }

// Create and load DeepSeek-V4.1-Flash engine from "key=value" lines.
// Keys: main_dir, engram_path, stripe_f_path, hot_file, max_ctx, ram_gb, reserve0, reserve1, dense_q4,
//       threads, use_gpu1, use_dspark, conf_thresh, use_h2d_ram, use_p3_ram, use_vram_swap, use_shadow,
//       host_skip, tail_skip, eos_ids, temperature, top_p, top_k, seed, verbose.
DS41_API void* ds41_create(const char* kv_text) {
    try {
        auto* h = new DS41Handle();
        h->opt.main_dir = "D:\\LLM\\ds41-maya-s";
        h->opt.engram_path = "F:\\LLM\\ds41-maya-s\\DeepSeek-V4.1-Flash-1214-Maya-S-IQ2_XXS-00005-of-00005.gguf";
        h->opt.stripe_f_path = "F:\\LLM\\ds41-maya-s\\cold_stripe_f.bin";
        h->opt.max_ctx = 131072;
        h->opt.ram_gb = 34.0;
        h->opt.dev0_reserve_mb = 680;
        h->opt.dev1_reserve_mb = 280;
        h->opt.dense_q4 = 1;
        h->opt.dspark_conf_thresh = 0.25f;

        std::istringstream in(kv_text ? kv_text : "");
        std::string line;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty() || line[0] == '#') continue;
            const size_t eq = line.find('=');
            if (eq == std::string::npos) continue;
            const std::string k = line.substr(0, eq), v = line.substr(eq + 1);
            auto I = [&]() { return std::stoi(v); };
            auto F = [&]() { return std::stof(v); };
            auto B = [&]() { return (v == "1" || v == "true" || v == "True") ? 1 : 0; };
            if (k == "main_dir") h->opt.main_dir = v;
            else if (k == "engram_path") h->opt.engram_path = v;
            else if (k == "stripe_f_path") h->opt.stripe_f_path = v;
            else if (k == "hot_file") h->opt.hot_file = v;
            else if (k == "max_ctx" || k == "ctx") h->opt.max_ctx = I();
            else if (k == "ram_gb") h->opt.ram_gb = std::stod(v);
            else if (k == "reserve0") h->opt.dev0_reserve_mb = I();
            else if (k == "reserve1") h->opt.dev1_reserve_mb = I();
            else if (k == "dense_q4") h->opt.dense_q4 = I();
            else if (k == "threads") h->opt.cpu_threads = I();
            else if (k == "use_gpu1") h->opt.use_gpu1 = B();
            else if (k == "use_dspark") h->opt.use_dspark = B();
            else if (k == "conf_thresh") h->opt.dspark_conf_thresh = F();
            else if (k == "use_h2d_ram") h->opt.use_h2d_ram = I();
            else if (k == "use_p3_ram") h->opt.use_p3_ram = I();
            else if (k == "use_vram_swap") h->opt.use_vram_swap = B();
            else if (k == "use_shadow") h->opt.use_shadow = B();
            else if (k == "host_skip") h->opt.host_skip_thresh = F();
            else if (k == "tail_skip") h->opt.tail_skip_thresh = F();
            else if (k == "temperature") h->temperature = F();
            else if (k == "top_p") h->top_p = F();
            else if (k == "top_k") h->top_k = I();
            else if (k == "seed") h->rng_state = splitmix64_seed((uint32_t)std::stoul(v));
            else if (k == "verbose") h->opt.verbose = B();
            else if (k == "eos_ids") {
                h->n_eos = 0;
                std::istringstream es(v);
                std::string tok;
                while (std::getline(es, tok, ',') && h->n_eos < 4) {
                    if (!tok.empty()) h->eos_ids[h->n_eos++] = std::stoi(tok);
                }
            }
        }
        std::string err;
        if (!h->eng.load(h->opt, &err)) {
            g_err = err;
            delete h;
            return nullptr;
        }
        h->scratch_q.assign((size_t)std::max(1, h->eng.vocab_size()), 0.0f);
        g_err.clear();
        return h;
    } catch (const std::exception& e) {
        g_err = e.what();
        return nullptr;
    }
}

DS41_API void ds41_destroy(void* ptr) {
    if (!ptr) return;
    auto* h = (DS41Handle*)ptr;
    h->eng.unload();
    delete h;
}

DS41_API void ds41_reset(void* ptr) {
    if (!ptr) return;
    auto* h = (DS41Handle*)ptr;
    h->eng.reset();
    h->pos = 0;
    h->cur_tok = -1;
    h->fed_toks.clear();
}

DS41_API int ds41_max_ctx(void* ptr) { return ptr ? ((DS41Handle*)ptr)->eng.max_ctx() : 0; }
DS41_API int ds41_has_dspark(void* ptr) { return (ptr && ((DS41Handle*)ptr)->eng.has_dspark()) ? 1 : 0; }
DS41_API int ds41_pos(void* ptr) { return ptr ? ((DS41Handle*)ptr)->pos : 0; }
DS41_API int ds41_cur_tok(void* ptr) { return ptr ? ((DS41Handle*)ptr)->cur_tok : -1; }

DS41_API int ds41_history(void* ptr, int* out, int cap) {
    if (!ptr) return 0;
    auto* h = (DS41Handle*)ptr;
    const int n = (int)h->fed_toks.size();
    if (out && cap > 0 && n > 0) {
        const int c = std::min(n, cap);
        memcpy(out, h->fed_toks.data(), (size_t)c * sizeof(int32_t));
    }
    return n;
}

DS41_API void ds41_set_host_skip(void* ptr, float thresh) {
    if (!ptr) return;
    auto* h = (DS41Handle*)ptr;
    h->opt.host_skip_thresh = std::max(0.0f, thresh);
    h->eng.set_host_skip(h->opt.host_skip_thresh);
}

DS41_API void ds41_set_tail_skip(void* ptr, float thresh) {
    if (!ptr) return;
    auto* h = (DS41Handle*)ptr;
    h->opt.tail_skip_thresh = std::max(0.0f, thresh);
    h->eng.set_tail_skip(h->opt.tail_skip_thresh);
}

DS41_API void ds41_set_dspark(void* ptr, int on, float conf_thresh) {
    if (!ptr) return;
    auto* h = (DS41Handle*)ptr;
    h->eng.set_use_dspark(on != 0);
    h->eng.set_dspark_conf_thresh(conf_thresh);
}

DS41_API void ds41_set_shadow(void* ptr, int on) {
    if (!ptr) return;
    auto* h = (DS41Handle*)ptr;
    h->opt.use_shadow = (on != 0) ? 1 : 0;
    h->eng.set_use_shadow(on != 0);
}

DS41_API void ds41_set_sampling(void* ptr, float temperature, float top_p, int top_k, uint32_t seed) {
    if (!ptr) return;
    auto* h = (DS41Handle*)ptr;
    h->temperature = temperature;
    h->top_p = top_p;
    h->top_k = top_k;
    h->rng_state = splitmix64_seed(seed);
}

// Fresh prefill from pos=0. Returns first predicted token (not yet fed into KV), or -1 on error.
DS41_API int ds41_prefill(void* ptr, const int* toks, int n) {
    if (!ptr || !toks || n <= 0) { g_err = "ds41_prefill: empty prompt"; return -1; }
    try {
        auto* h = (DS41Handle*)ptr;
        if (n >= h->eng.max_ctx()) {
            g_err = "prompt length (" + std::to_string(n) + ") exceeds max_ctx (" + std::to_string(h->eng.max_ctx()) + ")";
            return -1;
        }
        h->eng.reset();
        h->fed_toks.assign(toks, toks + n);
        int greedy = h->eng.prefill(toks, n, 0);
        int first = sample_from_logits(h, 0, greedy);
        h->pos = n;
        h->cur_tok = first;
        return first;
    } catch (const std::exception& e) {
        g_err = std::string("ds41_prefill exception: ") + e.what();
        return -1;
    }
}

// Append-only KV extension from current pos! Feeds toks[0..n-1] at [pos, pos+n) and returns first predicted token.
DS41_API int ds41_extend(void* ptr, const int* toks, int n) {
    if (!ptr || !toks || n <= 0) { g_err = "ds41_extend: empty suffix"; return -1; }
    try {
        auto* h = (DS41Handle*)ptr;
        if (h->pos + n >= h->eng.max_ctx()) {
            g_err = "extended prompt (" + std::to_string(h->pos + n) + ") exceeds max_ctx (" + std::to_string(h->eng.max_ctx()) + ")";
            return -1;
        }
        const int start_pos = h->pos;
        h->fed_toks.insert(h->fed_toks.end(), toks, toks + n);
        int greedy = h->eng.prefill(toks, n, start_pos);
        int first = sample_from_logits(h, 0, greedy);
        h->pos = start_pos + n;
        h->cur_tok = first;
        return first;
    } catch (const std::exception& e) {
        g_err = std::string("ds41_extend exception: ") + e.what();
        return -1;
    }
}

// Perform one decode step (DSpark block-5 speculative verify: greedy at T=0, exact Leviathan lossless sampling at T>0).
// Emits 1..6 tokens into out_toks[0..n_emitted-1]. Stops early if EOS is emitted or max_emit reached.
// Returns n_emitted (>=0), or -1 on error.
DS41_API int ds41_decode_step(void* ptr, int max_emit,
                              int* out_toks, int* out_draft_proposed, int* out_draft_accepted,
                              int* out_hit_eos) {
    if (!ptr || !out_toks || max_emit <= 0) return 0;
    try {
        auto* h = (DS41Handle*)ptr;
        if (out_draft_proposed) *out_draft_proposed = 0;
        if (out_draft_accepted) *out_draft_accepted = 0;
        if (out_hit_eos) *out_hit_eos = 0;

        if (h->cur_tok < 0 || h->pos + 6 >= h->eng.max_ctx()) {
            if (out_hit_eos) *out_hit_eos = 1;
            return 0;
        }

        // Use DSpark 5-token block speculation for BOTH greedy (temp<=0) AND exact lossless Leviathan sampling (temp>0)!
        const bool use_spec = h->eng.has_dspark() && (max_emit >= 2);
        if (!use_spec) {
            int32_t in_tok = h->cur_tok;
            ds41::StepResult sr;
            h->eng.step(&in_tok, 1, h->pos, &sr);
            if (h->eng.has_dspark()) h->eng.dspark_sync_main(0, 1, h->pos);
            h->fed_toks.push_back(in_tok);
            h->pos += 1;
            int next_t = sample_from_logits(h, 0, sr.argmax[0]);
            h->cur_tok = next_t;
            out_toks[0] = next_t;
            if (is_eos(h, next_t)) {
                if (out_hit_eos) *out_hit_eos = 1;
            }
            return 1;
        }

        const bool stochastic = (h->temperature > 1e-5f);
        ds41::StepResult dr;
        if (!stochastic) {
            h->eng.dspark_draft(h->cur_tok, 0, h->pos - 1, &dr);
        } else {
            h->eng.dspark_draft_stochastic(h->cur_tok, h->pos - 1,
                                           h->temperature, h->top_p, h->top_k, &h->rng_state,
                                           &dr, h->draft_dists);
        }
        int nd = std::min(dr.n_draft, max_emit - 1);
        int32_t batch[6];
        batch[0] = h->cur_tok;
        for (int i = 0; i < nd; ++i) batch[1 + i] = dr.draft_toks[i];
        const int nt = 1 + nd;

        ds41::StepResult vr;
        h->eng.step(batch, nt, h->pos, &vr);

        int acc_draft = 0;
        int bonus = -1;
        bool draft_eos = false;
        if (!stochastic) {
            for (int i = 0; i < nd; ++i) {
                if (vr.argmax[i] == dr.draft_toks[i]) {
                    acc_draft++;
                    if (is_eos(h, dr.draft_toks[i])) { draft_eos = true; break; }
                } else {
                    bonus = vr.argmax[i];
                    break;
                }
            }
            if (!draft_eos && bonus < 0) bonus = vr.argmax[acc_draft];
        } else {
            // Exact Leviathan et al. (2023) lossless speculative sampling:
            // draft d_i ~ q_i(x); accept iff u * q_i(d_i) < p_i(d_i); on reject sample residual norm(max(0, p_i - q_i))!
            // Single batched Gen-5 DMA of all nt target logits -> eliminates 3-5 per-token WDDM syncs/step!
            const int V = (int)h->scratch_q.size();
            int lv = 0;
            const float* all_logits = h->eng.fetch_logits_pinned_batch(nt, &lv);
            for (int i = 0; i < nd; ++i) {
                const int d_tok = dr.draft_toks[i];
                const auto& q_dist = h->draft_dists[i];
                float q_d = 0.0f;
                for (const auto& e : q_dist) { if (e.id == d_tok) { q_d = e.p; break; } }

                if (all_logits && lv > 0) {
                    ds41::build_dist_from_logits(all_logits + (size_t)i * lv, lv, h->temperature, h->top_p, h->top_k, h->target_dist);
                } else {
                    build_target_dist(h, i, h->target_dist);
                }
                float p_d = 0.0f;
                for (const auto& e : h->target_dist) { if (e.id == d_tok) { p_d = e.p; break; } }

                const double u = ds41::rng_u01(h->rng_state);
                if (q_d > 0.0f && u * (double)q_d < (double)p_d) {
                    acc_draft++;
                    if (is_eos(h, d_tok)) { draft_eos = true; break; }
                } else {
                    for (const auto& e : q_dist) {
                        if (e.id >= 0 && e.id < V) h->scratch_q[e.id] = e.p;
                    }
                    h->res_dist.clear();
                    for (const auto& e : h->target_dist) {
                        if (e.id >= 0 && e.id < V) {
                            float diff = e.p - h->scratch_q[e.id];
                            if (diff > 0.0f) h->res_dist.push_back({e.id, diff});
                        }
                    }
                    for (const auto& e : q_dist) {
                        if (e.id >= 0 && e.id < V) h->scratch_q[e.id] = 0.0f;
                    }
                    bonus = h->res_dist.empty()
                        ? ds41::sample_dist_entries(h->target_dist, h->rng_state, vr.argmax[i])
                        : ds41::sample_dist_entries(h->res_dist,    h->rng_state, vr.argmax[i]);
                    break;
                }
            }
            if (!draft_eos && bonus < 0) {
                if (all_logits && lv > 0) {
                    ds41::build_dist_from_logits(all_logits + (size_t)acc_draft * lv, lv, h->temperature, h->top_p, h->top_k, h->target_dist);
                } else {
                    build_target_dist(h, acc_draft, h->target_dist);
                }
                bonus = ds41::sample_dist_entries(h->target_dist, h->rng_state, vr.argmax[acc_draft]);
            }
        }

        int n_acc = 1 + acc_draft;
        if (out_draft_proposed) *out_draft_proposed = nd;
        if (out_draft_accepted) *out_draft_accepted = acc_draft;

        // Emit accepted draft tokens, plus the bonus verified token unless an accepted draft was already EOS!
        int emitted = 0;
        bool saw_eos = false;
        for (int i = 0; i < acc_draft; ++i) {
            int t = dr.draft_toks[i];
            out_toks[emitted++] = t;
            if (is_eos(h, t)) { saw_eos = true; break; }
        }
        if (!saw_eos) {
            // Sync KV for all n_acc fed tokens (cur_tok + acc_draft drafts)
            h->eng.dspark_sync_main(0, n_acc, h->pos);
            for (int i = 0; i < n_acc; ++i) h->fed_toks.push_back(batch[i]);
            h->pos += n_acc;
            out_toks[emitted++] = bonus;
            h->cur_tok = bonus;
            if (is_eos(h, bonus)) saw_eos = true;
        } else {
            // Stop BEFORE feeding EOS into KV (so multi-turn extend can seamlessly append EOS + <｜User｜>!)
            int n_keep = emitted; // keeps cur_tok + non-EOS drafts, excludes EOS!
            h->eng.dspark_sync_main(0, n_keep, h->pos);
            for (int i = 0; i < n_keep; ++i) h->fed_toks.push_back(batch[i]);
            h->pos += n_keep;
            h->cur_tok = out_toks[emitted - 1];
        }
        if (out_hit_eos) *out_hit_eos = saw_eos ? 1 : 0;
        return emitted;
    } catch (const std::exception& e) {
        g_err = std::string("ds41_decode_step exception: ") + e.what();
        return -1;
    }
}

DS41_API void ds41_get_stats(void* ptr, double* h2d_bw, uint64_t* lookups,
                             uint64_t* hits_g0, uint64_t* hits_g1, uint64_t* hits_ram, uint64_t* misses_ssd,
                             uint64_t* skipped) {
    if (!ptr) return;
    auto st = ((DS41Handle*)ptr)->eng.stats();
    if (h2d_bw) *h2d_bw = st.h2d_bw_gbs;
    if (lookups) *lookups = st.expert_lookups;
    if (hits_g0) *hits_g0 = st.hits_gpu0;
    if (hits_g1) *hits_g1 = st.hits_gpu1;
    if (hits_ram) *hits_ram = st.hits_ram;
    if (misses_ssd) *misses_ssd = st.misses_ssd;
    if (skipped) *skipped = st.ssd_skipped;
}

DS41_API void ds41_get_timings(void* ptr, uint64_t* steps, uint64_t* tokens,
                               double* dense_ms, double* engram_ms, double* gpu_exp_ms,
                               double* cpu_exp_ms, double* ssd_wait_ms, double* dspark_ms,
                               double* total_ms, uint64_t* shadow_hits, uint64_t* shadow_total,
                               double* shadow_ms, double* g0_ram_ms, double* release_ms, double* swap_ms,
                               uint64_t* ram_unpinned_hits) {
    if (!ptr) return;
    auto st = ((DS41Handle*)ptr)->eng.stats();
    if (steps) *steps = st.steps;
    if (tokens) *tokens = st.tokens;
    if (dense_ms) *dense_ms = st.dense_ms;
    if (engram_ms) *engram_ms = st.engram_ms;
    if (gpu_exp_ms) *gpu_exp_ms = st.gpu_exp_ms;
    if (cpu_exp_ms) *cpu_exp_ms = st.cpu_exp_ms;
    if (ssd_wait_ms) *ssd_wait_ms = st.ssd_wait_ms;
    if (dspark_ms) *dspark_ms = st.dspark_ms;
    if (total_ms) *total_ms = st.total_ms;
    if (shadow_hits) *shadow_hits = st.shadow_hits;
    if (shadow_total) *shadow_total = st.shadow_total;
    if (shadow_ms) *shadow_ms = st.shadow_ms;
    if (g0_ram_ms) *g0_ram_ms = st.g0_ram_ms;
    if (release_ms) *release_ms = st.release_ms;
    if (swap_ms) *swap_ms = st.swap_ms;
    if (ram_unpinned_hits) *ram_unpinned_hits = st.ram_unpinned_hits;
}

}  // extern "C"
