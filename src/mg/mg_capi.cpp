// C API DLL wrapper for Muse Glimmer 1.5 + DFlash-2 CUDA engine (mg.dll / libmg.so) used by server/serve_mg.py.
#include "mg_engine.h"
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

struct MGCkpt {
    int id = 0;
    int pos = 0;
    int cur_tok = -1;
    std::vector<int> fed_toks;
    std::vector<uint8_t> swa_data;   // 39 target SWA windows + 5 DFlash-2 SWA windows (global KV stays on GPU!)
};

struct MGSession {
    int pos = 0;
    int cur_tok = -1;
    std::vector<int> fed_toks;
    std::vector<uint8_t> data;       // 39 SWA + 13 Global NVFP4 [0..pos) + 5 DFlash-2 SWA
    std::vector<MGCkpt> ckpts;       // up to 3 preserved checkpoints for rollback after RAM restore
};

struct MGHandle {
    mg::Engine eng;
    mg::Options opt;
    mg::SamplingParams sp;
    int max_drafts = 15;             // DFlash-2 default: 15 draft tokens (block_size = 16)
    int eos_ids[4] = {200001, 200008, -1, -1};  // <|end_of_text|>, <|eot|>
    int n_eos = 2;

    // Per-sequence live state
    int pos = 0;
    int cur_tok = -1;
    std::vector<int> fed_toks;

    // Prefix-cache checkpoints along currently resident KV lineage
    std::vector<MGCkpt> ckpts;
    int next_ckpt_id = 1;

    // Parked sessions in host RAM
    std::unordered_map<int, MGSession> sessions;
    int next_sess_id = 1;
};

static inline bool handle_is_eos(const MGHandle* h, int tok) {
    for (int i = 0; i < h->n_eos; i++) if (tok == h->eos_ids[i]) return true;
    return false;
}

#ifdef _WIN32
#define MG_API __declspec(dllexport)
#else
#define MG_API __attribute__((visibility("default")))
#endif

extern "C" {

MG_API int mg_version() { return 1; }
MG_API const char* mg_last_error() { return g_err.c_str(); }

// Creates and loads Muse Glimmer 1.5 engine from "key=value" lines.
// Keys: model, draft, ctx, kv_fp4, dflash, gpu0_layers, pf_chunk, graphs, max_drafts,
//       temperature, top_p, top_k, seed, eos_ids, df_embd_norm, df_softcap_mode, verbose.
MG_API void* mg_create(const char* kv_text) {
    try {
        auto* h = new MGHandle();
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
            else if (k == "draft") h->opt.draft_dir = v;
            else if (k == "ctx") h->opt.max_ctx = I();
            else if (k == "kv_fp4") h->opt.kv_fp4 = B();
            else if (k == "dflash") h->opt.use_dflash = B();
            else if (k == "gpu0_layers") h->opt.gpu0_layers = I();
            else if (k == "pf_chunk") h->opt.pf_chunk = I();
            else if (k == "graphs") h->opt.use_graphs = B();
            else if (k == "max_drafts") h->max_drafts = std::max(0, std::min(15, I()));
            else if (k == "temperature") h->sp.temperature = F();
            else if (k == "top_p") h->sp.top_p = F();
            else if (k == "top_k") h->sp.top_k = I();
            else if (k == "seed") h->sp.seed = (uint32_t)std::stoul(v);
            else if (k == "df_embd_norm") h->opt.df_embd_norm = B();
            else if (k == "df_softcap_mode") h->opt.df_softcap_mode = I();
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
        if (h->opt.model_dir.empty()) {
            g_err = "mg_create: model directory not set";
            delete h;
            return nullptr;
        }
        std::string err;
        if (!h->eng.load(h->opt, &err)) {
            g_err = err;
            delete h;
            return nullptr;
        }
        h->eng.set_seed(h->sp.seed);
        g_err.clear();
        return h;
    } catch (const std::exception& e) {
        g_err = e.what();
        return nullptr;
    }
}

MG_API void mg_destroy(void* ptr) {
    if (!ptr) return;
    auto* h = (MGHandle*)ptr;
    h->eng.unload();
    delete h;
}

MG_API void mg_reset(void* ptr) {
    if (!ptr) return;
    auto* h = (MGHandle*)ptr;
    h->eng.reset();
    h->pos = 0;
    h->cur_tok = -1;
    h->fed_toks.clear();
    h->ckpts.clear();
}

MG_API int mg_max_ctx(void* ptr) { return ptr ? ((MGHandle*)ptr)->eng.max_ctx() : 0; }
MG_API int mg_has_dflash(void* ptr) { return (ptr && ((MGHandle*)ptr)->eng.has_dflash()) ? 1 : 0; }
MG_API int mg_split_layer(void* ptr) { return ptr ? ((MGHandle*)ptr)->eng.split_layer() : 0; }
MG_API int mg_pos(void* ptr) { return ptr ? ((MGHandle*)ptr)->pos : 0; }
MG_API int mg_cur_tok(void* ptr) { return ptr ? ((MGHandle*)ptr)->cur_tok : -1; }

MG_API int mg_history(void* ptr, int* out, int cap) {
    if (!ptr) return 0;
    auto* h = (MGHandle*)ptr;
    const int n = (int)h->fed_toks.size();
    if (out && cap > 0 && n > 0) {
        const int c = std::min(n, cap);
        memcpy(out, h->fed_toks.data(), (size_t)c * sizeof(int));
    }
    return n;
}

MG_API void mg_set_draft(void* ptr, int max_drafts) {
    if (!ptr) return;
    ((MGHandle*)ptr)->max_drafts = std::max(0, std::min(15, max_drafts));
}

MG_API void mg_set_sampling(void* ptr, float temperature, float top_p, int top_k, uint32_t seed) {
    if (!ptr) return;
    auto* h = (MGHandle*)ptr;
    h->sp.temperature = temperature;
    h->sp.top_p = top_p;
    h->sp.top_k = top_k;
    h->sp.seed = seed;
    h->eng.set_seed(seed);
}

MG_API int mg_prefill(void* ptr, const int* toks, int n) {
    if (!ptr || !toks || n <= 0) { g_err = "mg_prefill: empty prompt"; return -1; }
    auto* h = (MGHandle*)ptr;
    if (n >= h->opt.max_ctx) {
        g_err = "prompt length exceeds max_ctx (" + std::to_string(h->opt.max_ctx) + ")";
        return -1;
    }
    h->eng.reset();
    h->ckpts.clear();
    h->fed_toks.assign(toks, toks + n);
    const int first = h->eng.prefill(toks, n, 0, h->sp);
    h->pos = n;
    h->cur_tok = first;
    return first;
}

MG_API int mg_extend(void* ptr, const int* toks, int n) {
    if (!ptr || !toks || n <= 0) { g_err = "mg_extend: empty suffix"; return -1; }
    auto* h = (MGHandle*)ptr;
    if (h->pos + n >= h->opt.max_ctx) {
        g_err = "extended prompt length (" + std::to_string(h->pos + n) + ") exceeds max_ctx (" +
                std::to_string(h->opt.max_ctx) + ")";
        return -1;
    }
    const int start_pos = h->pos;
    h->fed_toks.insert(h->fed_toks.end(), toks, toks + n);
    const int first = h->eng.prefill(toks, n, start_pos, h->sp);
    h->pos = start_pos + n;
    h->cur_tok = first;
    return first;
}

// ---- Prefix-cache checkpoints (saves 39 target SWA + 5 DFlash-2 SWA active windows; global NVFP4 KV stays on GPU!)
MG_API int mg_ckpt_save(void* ptr) {
    if (!ptr) { g_err = "mg_ckpt_save: null handle"; return -1; }
    try {
        auto* h = (MGHandle*)ptr;
        if (h->pos <= 0) { g_err = "mg_ckpt_save: pos must be > 0"; return -1; }
        for (const auto& c : h->ckpts) if (c.pos == h->pos) return c.id;
        MGCkpt c;
        c.id = h->next_ckpt_id++;
        c.pos = h->pos;
        c.cur_tok = h->cur_tok;
        c.fed_toks = h->fed_toks;
        c.swa_data.resize(h->eng.ckpt_bytes(h->pos));
        h->eng.ckpt_save(c.swa_data.data(), h->pos);
        const int id = c.id;
        h->ckpts.push_back(std::move(c));
        return id;
    } catch (const std::exception& e) {
        g_err = e.what();
        return -1;
    }
}

MG_API int mg_ckpt_restore(void* ptr, int id) {
    if (!ptr) { g_err = "mg_ckpt_restore: null handle"; return -1; }
    try {
        auto* h = (MGHandle*)ptr;
        auto it = std::find_if(h->ckpts.begin(), h->ckpts.end(), [&](const MGCkpt& c) { return c.id == id; });
        if (it == h->ckpts.end()) { g_err = "mg_ckpt_restore: unknown checkpoint id"; return -1; }
        if (it->pos > h->pos) { g_err = "mg_ckpt_restore: checkpoint past current pos"; return -1; }
        h->eng.ckpt_load(it->swa_data.data(), it->pos);
        const int rpos = it->pos;
        h->pos = rpos;
        h->cur_tok = it->cur_tok;
        h->fed_toks = it->fed_toks;
        h->ckpts.erase(std::remove_if(h->ckpts.begin(), h->ckpts.end(), [&](const MGCkpt& c) { return c.pos > rpos; }),
                       h->ckpts.end());
        return rpos;
    } catch (const std::exception& e) {
        g_err = e.what();
        return -1;
    }
}

MG_API void mg_ckpt_drop(void* ptr, int id) {
    if (!ptr) return;
    auto* h = (MGHandle*)ptr;
    h->ckpts.erase(std::remove_if(h->ckpts.begin(), h->ckpts.end(), [&](const MGCkpt& c) { return c.id == id; }),
                   h->ckpts.end());
}

MG_API void mg_ckpt_clear(void* ptr) {
    if (ptr) ((MGHandle*)ptr)->ckpts.clear();
}

// ---- Multi-session RAM parking (39 SWA + 13 Global NVFP4 [0..pos) + 5 DFlash-2 SWA + up to 3 checkpoints!)
MG_API int mg_sess_save(void* ptr, int id) {
    if (!ptr) { g_err = "mg_sess_save: null handle"; return -1; }
    try {
        auto* h = (MGHandle*)ptr;
        if (id <= 0) id = h->next_sess_id++;
        MGSession& s = h->sessions[id];
        s.pos = h->pos;
        s.cur_tok = h->cur_tok;
        s.fed_toks = h->fed_toks;
        s.ckpts.clear();
        if (!h->ckpts.empty()) {
            std::vector<const MGCkpt*> valid;
            for (const auto& c : h->ckpts) if (c.pos <= h->pos) valid.push_back(&c);
            std::sort(valid.begin(), valid.end(), [](const MGCkpt* a, const MGCkpt* b) { return a->pos < b->pos; });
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

MG_API int mg_sess_load(void* ptr, int id) {
    if (!ptr) { g_err = "mg_sess_load: null handle"; return -1; }
    try {
        auto* h = (MGHandle*)ptr;
        auto it = h->sessions.find(id);
        if (it == h->sessions.end()) {
            g_err = "mg_sess_load: unknown session id " + std::to_string(id);
            return -1;
        }
        const MGSession& s = it->second;
        if (s.pos < 0 || s.pos > h->opt.max_ctx || s.data.size() != h->eng.state_bytes(s.pos)) {
            g_err = "mg_sess_load: corrupted session snapshot";
            return -1;
        }
        h->eng.state_load(s.data.data(), s.pos);
        h->pos = s.pos;
        h->cur_tok = s.cur_tok;
        h->fed_toks = s.fed_toks;
        h->ckpts = s.ckpts;
        return h->pos;
    } catch (const std::exception& e) {
        g_err = e.what();
        return -1;
    }
}

MG_API void mg_sess_drop(void* ptr, int id) {
    if (ptr) ((MGHandle*)ptr)->sessions.erase(id);
}

MG_API void mg_sess_clear(void* ptr) {
    if (ptr) ((MGHandle*)ptr)->sessions.clear();
}

MG_API long long mg_sess_bytes(void* ptr, int id) {
    if (!ptr) return 0;
    auto* h = (MGHandle*)ptr;
    if (id <= 0) return (long long)h->eng.state_bytes(h->pos);
    auto it = h->sessions.find(id);
    if (it == h->sessions.end()) return 0;
    long long b = (long long)it->second.data.size();
    for (const auto& c : it->second.ckpts) b += (long long)c.swa_data.size();
    return b;
}

// Executes one DFlash-2 speculative verify (or plain single-token) decode step.
// Emits 0..min(16, max_emit) non-EOS tokens into out_toks / out_drafted.
MG_API int mg_decode_step(void* ptr, int max_emit, int* out_toks, int* out_drafted,
                          int* out_prop, int* out_acc, int* out_eos) {
    if (out_prop) *out_prop = 0;
    if (out_acc) *out_acc = 0;
    if (out_eos) *out_eos = 0;
    if (!ptr || max_emit <= 0) return 0;
    auto* h = (MGHandle*)ptr;
    if (h->cur_tok < 0 || handle_is_eos(h, h->cur_tok)) {
        if (out_eos) *out_eos = 1;
        return 0;
    }
    if (h->pos >= h->opt.max_ctx) {
        if (out_eos) *out_eos = 1;
        return 0;
    }

    const int n_draft = (h->eng.has_dflash() && h->max_drafts > 0)
        ? std::min({h->max_drafts, max_emit - 1, h->opt.max_ctx - h->pos - 1})
        : 0;
    if (out_prop) *out_prop = std::max(0, n_draft);

    mg::VerifyOut vo{};
    h->eng.decode_dflash(h->cur_tok, h->pos, n_draft, max_emit, h->eos_ids, h->n_eos, h->sp, &vo);

    for (int k = 0; k < vo.n_commit; k++) h->fed_toks.push_back(vo.committed[k]);
    h->pos += vo.n_commit;
    h->cur_tok = vo.next_tok;
    if (out_acc) *out_acc = vo.n_acc;
    if (out_eos) *out_eos = vo.hit_eos;
    for (int k = 0; k < vo.n_emit; k++) {
        out_toks[k] = vo.toks[k];
        out_drafted[k] = vo.drafted[k];
    }
    return vo.n_emit;
}

}  // extern "C"
