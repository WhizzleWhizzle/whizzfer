// C API DLL wrapper for the Mistral 5 Nano engine (m5.dll) used by server/serve_m5.py.
#include "m5_engine.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>

static std::string g_err;

struct M5Handle {
    m5::Engine eng;
    m5::Options opt;
    int max_drafts = 3;
    float draft_thresh = 0.88f;
    float draft_joint = 0.76f;
    float draft1_thresh = 0.30f;
    int pf_min = 32;
    int eos_id = 2;
    // Per-sequence decode state (set by m5_prefill, advanced by m5_decode_step)
    int pos = 0;
    int cur_tok = -1;
    int d1 = -1;
    float p1 = 0.f;
    int win = 0;
    int rb_slot = 0;
};

extern "C" {

__declspec(dllexport) int m5_version() { return 1; }
__declspec(dllexport) const char* m5_last_error() { return g_err.c_str(); }

// Creates and loads the Mistral 5 Nano engine from "key=value" lines.
// Keys: model, ctx, threads, quant, mtp, c12, hot, hot_split, hot_file, draft_file, draft_vocab,
//       pf_cpu_mb, max_drafts, draft_thresh, draft_joint, draft1_thresh, eos_id, verbose.
__declspec(dllexport) void* m5_create(const char* kv_text) {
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

__declspec(dllexport) void m5_destroy(void* ptr) {
    if (!ptr) return;
    auto* h = (M5Handle*)ptr;
    h->eng.unload();
    delete h;
}

__declspec(dllexport) void m5_reset(void* ptr) {
    if (!ptr) return;
    auto* h = (M5Handle*)ptr;
    h->eng.reset();
    h->pos = 0;
    h->cur_tok = -1;
    h->d1 = -1;
    h->p1 = 0.f;
    h->win = 0;
    h->rb_slot = 0;
}

__declspec(dllexport) int m5_max_ctx(void* ptr) {
    return ptr ? ((M5Handle*)ptr)->opt.max_ctx : 0;
}

__declspec(dllexport) int m5_has_mtp(void* ptr) {
    return ptr && ((M5Handle*)ptr)->eng.has_mtp() ? 1 : 0;
}

__declspec(dllexport) int m5_pos(void* ptr) {
    return ptr ? ((M5Handle*)ptr)->pos : 0;
}

__declspec(dllexport) void m5_set_draft(void* ptr, int max_drafts, float draft_thresh, float draft_joint, float draft1_thresh) {
    if (!ptr) return;
    auto* h = (M5Handle*)ptr;
    h->max_drafts = std::max(0, std::min(3, max_drafts));
    h->draft_thresh = draft_thresh;
    h->draft_joint = draft_joint;
    h->draft1_thresh = draft1_thresh;
}

// Prefills toks[0..n-1] starting from position 0 (resets state first).
// Returns the first generated token id (>= 0), or -1 on error (see m5_last_error()).
__declspec(dllexport) int m5_prefill(void* ptr, const int* toks, int n) {
    if (!ptr || !toks || n <= 0) { g_err = "m5_prefill: empty prompt"; return -1; }
    auto* h = (M5Handle*)ptr;
    if (n >= h->opt.max_ctx) {
        g_err = "prompt length exceeds max_ctx (" + std::to_string(h->opt.max_ctx) + ")";
        return -1;
    }
    h->eng.reset();
    int pos = 0;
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

// Executes one confidence-gated multi-draft verify step (identical to m5_main.cpp decode loop).
// Emits 1..4 tokens into out_toks[0..*out_n-1] with out_drafted[k] = 1 for accepted drafts and 0 for the base/bonus token.
// Stops early if eos_id or max_ctx is hit; sets *out_eos = 1 when generation should stop.
// Returns number of tokens emitted (*out_n), or 0 when ctx is exhausted.
__declspec(dllexport) int m5_decode_step(void* ptr, int max_emit, int* out_toks, int* out_drafted,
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
        h->eng.step(&h->cur_tok, 1, h->pos, &so, nullptr, h->rb_slot ? m5::STEP_RB(h->rb_slot) : 0);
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
    if (hit_eos) {
        h->pos += acc + 1;
        h->cur_tok = h->eos_id;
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
