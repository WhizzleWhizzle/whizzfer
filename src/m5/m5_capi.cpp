// C API DLL wrapper for the Mistral 5 Nano engine (m5.dll) used by server/serve_m5.py.
#include "m5_engine.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

static std::string g_err;

struct M5Ckpt {
    int id = 0;
    int pos = 0;
    int cur_tok = -1;
    int d1 = -1;
    float p1 = 0.f;
    int win = 0;
    std::vector<int> fed_toks;
    std::vector<uint8_t> gdp_data;  // 32 GDP layers + MTP h (~31.7 MB); KV [0, pos) stays intact on GPU
};

struct M5Session {
    int pos = 0;
    int cur_tok = -1;
    int d1 = -1;
    float p1 = 0.f;
    int win = 0;
    std::vector<int> fed_toks;
    std::vector<uint8_t> data;
    std::vector<M5Ckpt> ckpts;      // up to 3 preserved checkpoints for rollback after RAM restore
};

struct M5Handle {
    m5::Engine eng;
    m5::Options opt;
    int max_drafts = 3;
    float draft_thresh = 0.88f;
    float draft_joint = 0.76f;
    float draft1_thresh = 0.30f;
    int pf_min = 32;
    int eos_id = 2;
    // Per-sequence decode state (set by m5_prefill/m5_extend, advanced by m5_decode_step)
    int pos = 0;
    int cur_tok = -1;
    int d1 = -1;
    float p1 = 0.f;
    int win = 0;
    int rb_slot = 0;
    std::vector<int> fed_toks;
    // Prefix-cache checkpoints along currently resident KV lineage
    std::vector<M5Ckpt> ckpts;
    int next_ckpt_id = 1;
    // Parked sessions in host RAM (keyed by positive integer slot id)
    std::unordered_map<int, M5Session> sessions;
    int next_sess_id = 1;
};

#ifdef _WIN32
#define M5_API __declspec(dllexport)
#else
#define M5_API __attribute__((visibility("default")))
#endif

extern "C" {

// API version: 1 = initial m5_create/prefill/decode_step;
// 2 = m5_extend, m5_history, m5_sess_save/load/drop/clear/bytes, hit_eos rollback fix;
// 3 = packed FP8 KV/IK + native DSA top-2048 + m5_ckpt_save/restore/drop/clear + parked-session ckpt persistence.
M5_API int m5_version() { return 3; }
M5_API const char* m5_last_error() { return g_err.c_str(); }

// Creates and loads the Mistral 5 Nano engine from "key=value" lines.
// Keys: model, ctx, threads, quant, mtp, c12, hot, hot_split, hot_file, draft_file, draft_vocab,
//       pf_cpu_mb, max_drafts, draft_thresh, draft_joint, draft1_thresh, eos_id, verbose.
M5_API void* m5_create(const char* kv_text) {
    try {
        auto* h = new M5Handle();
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
            if (k == "model") h->opt.model_dir = v;
            else if (k == "ctx") h->opt.max_ctx = I();
            else if (k == "threads") h->opt.cpu_threads = I();
            else if (k == "quant") h->opt.quant = B();
            else if (k == "mtp") h->opt.mtp = B();
            else if (k == "c12") h->opt.c12 = B();
            else if (k == "hot") h->opt.hot = B();
            else if (k == "hot_split") h->opt.hot_split = I();
            else if (k == "hot_file") h->opt.hot_file = v;
            else if (k == "draft_file") h->opt.draft_file = v;
            else if (k == "draft_vocab") h->opt.draft_vocab = I();
            else if (k == "pf_cpu_mb") h->opt.pf_cpu_mb = I();
            else if (k == "max_drafts") h->max_drafts = std::max(0, std::min(3, I()));
            else if (k == "draft_thresh") h->draft_thresh = F();
            else if (k == "draft_joint") h->draft_joint = F();
            else if (k == "draft1_thresh") h->draft1_thresh = F();
            else if (k == "eos_id") h->eos_id = I();
            else if (k == "dense_attn") h->opt.dense_attn = B();
            else if (k == "verbose") h->opt.verbose = B();
        }
        if (h->opt.model_dir.empty()) {
            g_err = "m5_create: model directory not set";
            delete h;
            return nullptr;
        }
        std::string err;
        if (!h->eng.load(h->opt, &err)) {
            g_err = err;
            delete h;
            return nullptr;
        }
        g_err.clear();
        return h;
    } catch (const std::exception& e) {
        g_err = e.what();
        return nullptr;
    }
}

M5_API void m5_destroy(void* ptr) {
    if (!ptr) return;
    auto* h = (M5Handle*)ptr;
    h->eng.unload();
    delete h;
}

M5_API void m5_reset(void* ptr) {
    if (!ptr) return;
    auto* h = (M5Handle*)ptr;
    h->eng.reset();
    h->pos = 0;
    h->cur_tok = -1;
    h->d1 = -1;
    h->p1 = 0.f;
    h->win = 0;
    h->rb_slot = 0;
    h->fed_toks.clear();
    h->ckpts.clear();
}

M5_API int m5_max_ctx(void* ptr) {
    return ptr ? ((M5Handle*)ptr)->opt.max_ctx : 0;
}

M5_API int m5_has_mtp(void* ptr) {
    return ptr && ((M5Handle*)ptr)->eng.has_mtp() ? 1 : 0;
}

M5_API int m5_pos(void* ptr) {
    return ptr ? ((M5Handle*)ptr)->pos : 0;
}

M5_API int m5_cur_tok(void* ptr) {
    return ptr ? ((M5Handle*)ptr)->cur_tok : -1;
}

M5_API int m5_history(void* ptr, int* out, int cap) {
    if (!ptr) return 0;
    auto* h = (M5Handle*)ptr;
    const int n = (int)h->fed_toks.size();
    if (out && cap > 0 && n > 0) {
        const int c = std::min(n, cap);
        memcpy(out, h->fed_toks.data(), (size_t)c * sizeof(int));
    }
    return n;
}

M5_API void m5_set_draft(void* ptr, int max_drafts, float draft_thresh, float draft_joint, float draft1_thresh) {
    if (!ptr) return;
    auto* h = (M5Handle*)ptr;
    h->max_drafts = std::max(0, std::min(3, max_drafts));
    h->draft_thresh = draft_thresh;
    h->draft_joint = draft_joint;
    h->draft1_thresh = draft1_thresh;
}

static int feed_tail(M5Handle* h, const int* toks, int n, int start_pos) {
    int pos = start_pos;
    int nb = 0;
    if (h->eng.prefill_max() > 0 && n > 1 && (n - 1) >= h->pf_min) {
        nb = n - 1;
        h->eng.prefill(toks, nb, pos);
        pos += nb;
    }
    m5::StepOut so{};
    int last = 0;
    for (int i = nb; i < n;) {
        const int m = (n - i >= 2 && (n - i) % 2 == 0) ? 2 : 1;
        int nx[2];
        for (int k = 0; k < m; k++) nx[k] = (i + k + 1 < n) ? toks[i + k + 1] : -1;
        h->eng.step(&toks[i], m, pos, &so, nx, 0);
        last = m - 1;
        i += m;
        pos += m;
    }
    h->pos = pos;
    h->cur_tok = so.argmax[last];
    h->d1 = so.draft[last];
    h->p1 = so.draft_prob[last];
    h->win = last;
    h->rb_slot = 0;
    return h->cur_tok;
}

// Prefills toks[0..n-1] starting from position 0 (resets state first).
// Returns the first generated token id (>= 0), or -1 on error (see m5_last_error()).
M5_API int m5_prefill(void* ptr, const int* toks, int n) {
    if (!ptr || !toks || n <= 0) { g_err = "m5_prefill: empty prompt"; return -1; }
    auto* h = (M5Handle*)ptr;
    if (n >= h->opt.max_ctx) {
        g_err = "prompt length exceeds max_ctx (" + std::to_string(h->opt.max_ctx) + ")";
        return -1;
    }
    h->eng.reset();
    h->ckpts.clear();
    h->fed_toks.assign(toks, toks + n);
    return feed_tail(h, toks, n, 0);
}

// Extends the live sequence from current h->pos with toks[0..n-1] (without resetting).
// Materializes any pending GDP shadow rollback first. Returns first generated token id (>= 0), or -1 on error.
M5_API int m5_extend(void* ptr, const int* toks, int n) {
    if (!ptr || !toks || n <= 0) { g_err = "m5_extend: empty suffix"; return -1; }
    auto* h = (M5Handle*)ptr;
    if (h->pos + n >= h->opt.max_ctx) {
        g_err = "extended prompt length (" + std::to_string(h->pos + n) + ") exceeds max_ctx (" +
                std::to_string(h->opt.max_ctx) + ")";
        return -1;
    }
    if (h->rb_slot != 0) {
        h->eng.materialize_rb(h->rb_slot);
        h->rb_slot = 0;
    }
    const int start_pos = h->pos;
    h->fed_toks.insert(h->fed_toks.end(), toks, toks + n);
    return feed_tail(h, toks, n, start_pos);
}

// ---- prefix-cache checkpoints (API version 3, ~31.7 MB GDP recurrent state each)
M5_API int m5_ckpt_save(void* ptr) {
    if (!ptr) { g_err = "m5_ckpt_save: null handle"; return -1; }
    try {
        auto* h = (M5Handle*)ptr;
        if (h->pos <= 0) { g_err = "m5_ckpt_save: pos must be > 0"; return -1; }
        for (const auto& c : h->ckpts) if (c.pos == h->pos) return c.id;
        if (h->rb_slot != 0) {
            h->eng.materialize_rb(h->rb_slot);
            h->rb_slot = 0;
        }
        M5Ckpt c;
        c.id = h->next_ckpt_id++;
        c.pos = h->pos;
        c.cur_tok = h->cur_tok;
        c.d1 = h->d1;
        c.p1 = h->p1;
        c.win = h->win;
        c.fed_toks = h->fed_toks;
        c.gdp_data.resize(h->eng.gdp_state_bytes());
        h->eng.gdp_state_save(c.gdp_data.data());
        const int id = c.id;
        h->ckpts.push_back(std::move(c));
        return id;
    } catch (const std::exception& e) {
        g_err = e.what();
        return -1;
    }
}

M5_API int m5_ckpt_restore(void* ptr, int id) {
    if (!ptr) { g_err = "m5_ckpt_restore: null handle"; return -1; }
    try {
        auto* h = (M5Handle*)ptr;
        auto it = std::find_if(h->ckpts.begin(), h->ckpts.end(), [&](const M5Ckpt& c) { return c.id == id; });
        if (it == h->ckpts.end()) { g_err = "m5_ckpt_restore: unknown checkpoint id"; return -1; }
        if (it->pos > h->pos) { g_err = "m5_ckpt_restore: checkpoint past current pos"; return -1; }
        h->eng.gdp_state_load(it->gdp_data.data());
        const int rpos = it->pos;
        h->pos = rpos;
        h->cur_tok = it->cur_tok;
        h->d1 = -1;
        h->p1 = 0.f;
        h->win = 0;
        h->rb_slot = 0;
        h->fed_toks = it->fed_toks;
        h->ckpts.erase(std::remove_if(h->ckpts.begin(), h->ckpts.end(), [&](const M5Ckpt& c) { return c.pos > rpos; }),
                       h->ckpts.end());
        return rpos;
    } catch (const std::exception& e) {
        g_err = e.what();
        return -1;
    }
}

M5_API void m5_ckpt_drop(void* ptr, int id) {
    if (!ptr) return;
    auto* h = (M5Handle*)ptr;
    h->ckpts.erase(std::remove_if(h->ckpts.begin(), h->ckpts.end(), [&](const M5Ckpt& c) { return c.id == id; }),
                   h->ckpts.end());
}

M5_API void m5_ckpt_clear(void* ptr) {
    if (ptr) ((M5Handle*)ptr)->ckpts.clear();
}

// ---- multi-session KV/state store (API version 2+)
M5_API int m5_sess_save(void* ptr, int id) {
    if (!ptr) { g_err = "m5_sess_save: null handle"; return -1; }
    try {
        auto* h = (M5Handle*)ptr;
        if (h->rb_slot != 0) {
            h->eng.materialize_rb(h->rb_slot);
            h->rb_slot = 0;
        }
        if (id <= 0) id = h->next_sess_id++;
        M5Session& s = h->sessions[id];
        s.pos = h->pos;
        s.cur_tok = h->cur_tok;
        s.d1 = h->d1;
        s.p1 = h->p1;
        s.win = h->win;
        s.fed_toks = h->fed_toks;
        // Preserve up to 3 checkpoints (earliest sys/prefix + 2 most recent) for rollback after RAM restore
        s.ckpts.clear();
        if (!h->ckpts.empty()) {
            std::vector<const M5Ckpt*> valid;
            for (const auto& c : h->ckpts) if (c.pos <= h->pos) valid.push_back(&c);
            std::sort(valid.begin(), valid.end(), [](const M5Ckpt* a, const M5Ckpt* b) { return a->pos < b->pos; });
            if (valid.size() <= 3) {
                for (const auto* c : valid) s.ckpts.push_back(*c);
            } else {
                s.ckpts.push_back(*valid.front());
                s.ckpts.push_back(*valid[valid.size() - 2]);
                s.ckpts.push_back(*valid.back());
            }
        }
        s.data.resize(h->eng.state_bytes(h->pos));
        h->eng.state_save(s.data.data(), h->pos);
        return id;
    } catch (const std::exception& e) {
        g_err = e.what();
        return -1;
    }
}

M5_API int m5_sess_load(void* ptr, int id) {
    if (!ptr) { g_err = "m5_sess_load: null handle"; return -1; }
    try {
        auto* h = (M5Handle*)ptr;
        auto it = h->sessions.find(id);
        if (it == h->sessions.end()) {
            g_err = "m5_sess_load: unknown session id " + std::to_string(id);
            return -1;
        }
        const M5Session& s = it->second;
        if (s.pos < 0 || s.pos > h->opt.max_ctx || s.data.size() != h->eng.state_bytes(s.pos)) {
            g_err = "m5_sess_load: corrupted session snapshot";
            return -1;
        }
        h->eng.state_load(s.data.data(), s.pos);
        h->pos = s.pos;
        h->cur_tok = s.cur_tok;
        h->d1 = s.d1;
        h->p1 = s.p1;
        h->win = s.win;
        h->rb_slot = 0;
        h->fed_toks = s.fed_toks;
        h->ckpts = s.ckpts;
        return h->pos;
    } catch (const std::exception& e) {
        g_err = e.what();
        return -1;
    }
}

M5_API void m5_sess_drop(void* ptr, int id) {
    if (ptr) ((M5Handle*)ptr)->sessions.erase(id);
}

M5_API void m5_sess_clear(void* ptr) {
    if (ptr) ((M5Handle*)ptr)->sessions.clear();
}

M5_API long long m5_sess_bytes(void* ptr, int id) {
    if (!ptr) return 0;
    auto* h = (M5Handle*)ptr;
    if (id <= 0) return (long long)h->eng.state_bytes(h->pos);
    auto it = h->sessions.find(id);
    if (it == h->sessions.end()) return 0;
    long long b = (long long)it->second.data.size();
    for (const auto& c : it->second.ckpts) b += (long long)c.gdp_data.size();
    return b;
}

// Executes one confidence-gated multi-draft verify step (identical to m5_main.cpp decode loop).
// Emits 1..4 tokens into out_toks[0..*out_n-1] with out_drafted[k] = 1 for accepted drafts and 0 for the base/bonus token.
// Stops early if eos_id or max_ctx is hit; sets *out_eos = 1 when generation should stop.
// Returns number of tokens emitted (*out_n), or 0 when ctx is exhausted.
M5_API int m5_decode_step(void* ptr, int max_emit, int* out_toks, int* out_drafted,
                                         int* out_prop, int* out_acc, int* out_eos) {
    if (out_prop) *out_prop = 0;
    if (out_acc) *out_acc = 0;
    if (out_eos) *out_eos = 0;
    if (!ptr || max_emit <= 0) return 0;
    auto* h = (M5Handle*)ptr;
    if (h->cur_tok < 0 || h->cur_tok == h->eos_id) {
        if (out_eos) *out_eos = 1;
        return 0;
    }
    if (h->pos >= h->opt.max_ctx) {
        if (out_eos) *out_eos = 1;
        return 0;
    }
    const bool use_mtp = h->eng.has_mtp() && h->max_drafts > 0 && (h->pos + 2 <= h->opt.max_ctx);
    m5::StepOut so{};
    int emitted = 0;

    if (!use_mtp) {
        const int fed = h->cur_tok;
        h->eng.step(&fed, 1, h->pos, &so, nullptr, h->rb_slot ? m5::STEP_RB(h->rb_slot) : 0);
        h->fed_toks.push_back(fed);
        h->pos++;
        h->rb_slot = 0;
        h->cur_tok = so.argmax[0];
        h->d1 = so.draft[0];
        h->p1 = so.draft_prob[0];
        h->win = 0;
        if (h->cur_tok == h->eos_id) {
            if (out_eos) *out_eos = 1;
            return 0;
        }
        out_toks[0] = h->cur_tok;
        out_drafted[0] = 0;
        return 1;
    }

    int tk[4];
    tk[0] = h->cur_tok;
    int n = 1;
    if (h->d1 >= 0 && max_emit > 1 && h->p1 >= h->draft1_thresh) {
        tk[n++] = h->d1;
        int cur_d = h->d1, cur_src = h->win, cur_pos = h->pos;
        float p_joint = h->p1;
        while (n - 1 < h->max_drafts && h->pos + n + 1 <= h->opt.max_ctx && n < max_emit
               && cur_d != h->eos_id && p_joint >= h->draft_thresh) {
            int nd = -1;
            float np = 0.f;
            h->eng.mtp_next(cur_d, cur_pos, cur_src, &nd, &np);
            if (nd < 0) break;
            p_joint *= np;
            if (p_joint < h->draft_joint) break;
            tk[n++] = nd;
            cur_d = nd;
            cur_src = 0;
            cur_pos++;
        }
    }
    if (out_prop) *out_prop = n - 1;
    h->eng.step(tk, n, h->pos, &so, nullptr, (n > 1 ? m5::STEP_SHADOW : 0) | (h->rb_slot ? m5::STEP_RB(h->rb_slot) : 0));

    int acc = 0;
    bool hit_eos = false;
    while (acc < n - 1 && so.argmax[acc] == tk[acc + 1]) {
        const int tok_ok = tk[acc + 1];
        acc++;
        if (tok_ok == h->eos_id) { hit_eos = true; break; }
        out_toks[emitted] = tok_ok;
        out_drafted[emitted] = 1;
        emitted++;
        if (emitted >= max_emit) break;
    }
    if (out_acc) *out_acc = acc;
    for (int k = 0; k <= acc; k++) h->fed_toks.push_back(tk[k]);
    if (hit_eos) {
        h->pos += acc + 1;
        h->rb_slot = (acc < n - 1) ? (acc + 1) : 0;
        h->cur_tok = h->eos_id;
        h->d1 = -1;
        h->p1 = 0.f;
        h->win = acc;
        if (out_eos) *out_eos = 1;
        return emitted;
    }
    if (emitted >= max_emit) {
        h->win = acc;
        h->cur_tok = so.argmax[acc];
        h->d1 = so.draft[acc];
        h->p1 = so.draft_prob[acc];
        h->pos += acc + 1;
        h->rb_slot = (acc < n - 1) ? (acc + 1) : 0;
        return emitted;
    }
    h->win = acc;
    h->cur_tok = so.argmax[acc];
    h->d1 = so.draft[acc];
    h->p1 = so.draft_prob[acc];
    h->pos += acc + 1;
    h->rb_slot = (acc < n - 1) ? (acc + 1) : 0;
    if (h->cur_tok == h->eos_id) {
        if (out_eos) *out_eos = 1;
        return emitted;
    }
    out_toks[emitted] = h->cur_tok;
    out_drafted[emitted] = 0;
    emitted++;
    return emitted;
}

}  // extern "C"
