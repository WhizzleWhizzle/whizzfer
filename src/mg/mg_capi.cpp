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

struct MGSlotState {
    int pos = 0;
    int cur_tok = -1;
    std::vector<int> fed_toks;
    mg::SamplingParams sp;
};

struct MGHandle {
    mg::Engine eng;
    mg::Options opt;
    mg::SamplingParams sp;
    int max_drafts = 15;             // DFlash-2 default: 15 draft tokens (block_size = 16)
    int eos_ids[4] = {200001, 200008, -1, -1};  // <|end_of_text|>, <|eot|>
    int n_eos = 2;

    // Per-slot live state (slot 0 == legacy single-stream API)
    std::vector<MGSlotState> slots;

    // Prefix-cache checkpoints along slot 0 resident KV lineage
    std::vector<MGCkpt> ckpts;
    int next_ckpt_id = 1;

    // Parked sessions in host RAM
    std::unordered_map<int, MGSession> sessions;
    int next_sess_id = 1;

    bool valid_slot(int s) const { return s >= 0 && s < (int)slots.size(); }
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

MG_API int mg_version() { return 3; }
MG_API const char* mg_last_error() { return g_err.c_str(); }

// Creates and loads Muse Glimmer 1.5 engine from "key=value" lines.
// Keys: model, draft, ctx, max_slots, kv_fp4, dflash, gpu0_layers, pf_chunk, graphs, max_drafts,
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
            else if (k == "max_slots") h->opt.max_slots = std::max(1, std::min(64, I()));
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
        h->slots.resize(h->eng.max_slots());
        for (auto& st : h->slots) st.sp = h->sp;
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
    for (auto& st : h->slots) {
        st.pos = 0;
        st.cur_tok = -1;
        st.fed_toks.clear();
    }
    h->ckpts.clear();
}

MG_API int mg_max_ctx(void* ptr) { return ptr ? ((MGHandle*)ptr)->eng.max_ctx() : 0; }
MG_API int mg_max_slots(void* ptr) { return ptr ? ((MGHandle*)ptr)->eng.max_slots() : 0; }
MG_API int mg_has_dflash(void* ptr) { return (ptr && ((MGHandle*)ptr)->eng.has_dflash()) ? 1 : 0; }
MG_API int mg_split_layer(void* ptr) { return ptr ? ((MGHandle*)ptr)->eng.split_layer() : 0; }
MG_API int mg_pos(void* ptr) { return ptr ? ((MGHandle*)ptr)->slots[0].pos : 0; }
MG_API int mg_cur_tok(void* ptr) { return ptr ? ((MGHandle*)ptr)->slots[0].cur_tok : -1; }

MG_API int mg_history(void* ptr, int* out, int cap) {
    if (!ptr) return 0;
    auto* h = (MGHandle*)ptr;
    const auto& ft = h->slots[0].fed_toks;
    const int n = (int)ft.size();
    if (out && cap > 0 && n > 0) {
        const int c = std::min(n, cap);
        memcpy(out, ft.data(), (size_t)c * sizeof(int));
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
    h->slots[0].sp = h->sp;
    h->eng.set_slot_seed(0, seed);
}

// ============================================================================
// Multi-Slot Continuous-Batching C API (v3, mirrors mg2_capi.cpp)
// ============================================================================

MG_API void mg_slot_reset(void* ptr, int slot) {
    if (!ptr) return;
    auto* h = (MGHandle*)ptr;
    if (!h->valid_slot(slot)) return;
    h->eng.reset_slot(slot);
    h->slots[slot].pos = 0;
    h->slots[slot].cur_tok = -1;
    h->slots[slot].fed_toks.clear();
    if (slot == 0) h->ckpts.clear();
}

MG_API int mg_slot_pos(void* ptr, int slot) {
    if (!ptr) return 0;
    auto* h = (MGHandle*)ptr;
    return h->valid_slot(slot) ? h->slots[slot].pos : 0;
}

MG_API int mg_slot_cur_tok(void* ptr, int slot) {
    if (!ptr) return -1;
    auto* h = (MGHandle*)ptr;
    return h->valid_slot(slot) ? h->slots[slot].cur_tok : -1;
}

MG_API int mg_slot_has_dflash(void* ptr, int slot) {
    if (!ptr) return 0;
    auto* h = (MGHandle*)ptr;
    if (!h->valid_slot(slot)) return 0;
    return h->eng.slot_has_dflash(slot, h->slots[slot].pos) ? 1 : 0;
}

MG_API int mg_slot_history(void* ptr, int slot, int* out, int cap) {
    if (!ptr) return 0;
    auto* h = (MGHandle*)ptr;
    if (!h->valid_slot(slot)) return 0;
    const auto& ft = h->slots[slot].fed_toks;
    const int n = (int)ft.size();
    if (out && cap > 0 && n > 0) {
        const int c = std::min(n, cap);
        memcpy(out, ft.data(), (size_t)c * sizeof(int));
    }
    return n;
}

MG_API void mg_slot_set_sampling(void* ptr, int slot, float temperature, float top_p, int top_k, uint32_t seed) {
    if (!ptr) return;
    auto* h = (MGHandle*)ptr;
    if (!h->valid_slot(slot)) return;
    h->slots[slot].sp.temperature = temperature;
    h->slots[slot].sp.top_p = top_p;
    h->slots[slot].sp.top_k = top_k;
    h->slots[slot].sp.seed = seed;
    h->eng.set_slot_seed(slot, seed);
}

MG_API int mg_slot_fork(void* ptr, int src_slot, int dst_slot, int n_prefix) {
    if (!ptr) { g_err = "mg_slot_fork: null handle"; return -1; }
    auto* h = (MGHandle*)ptr;
    if (!h->valid_slot(src_slot) || !h->valid_slot(dst_slot)) { g_err = "mg_slot_fork: invalid slot"; return -1; }
    if (n_prefix < 0 || n_prefix > h->slots[src_slot].pos) { g_err = "mg_slot_fork: invalid n_prefix"; return -1; }
    if (n_prefix > 0) {
        const int oldest_needed = std::max(0, n_prefix - 2048);
        if (h->slots[src_slot].pos > oldest_needed + 4096) {
            g_err = "mg_slot_fork: SWA ring at n_prefix was overwritten";
            return -1;
        }
    }
    if (src_slot != dst_slot) {
        if (n_prefix > 0) h->eng.fork_slot(src_slot, dst_slot, n_prefix);
        else h->eng.reset_slot(dst_slot);
    }
    auto& dst = h->slots[dst_slot];
    const auto& src = h->slots[src_slot];
    dst.fed_toks.assign(src.fed_toks.begin(), src.fed_toks.begin() + n_prefix);
    dst.pos = n_prefix;
    dst.cur_tok = (n_prefix == src.pos) ? src.cur_tok : -1;
    if (dst_slot == 0) h->ckpts.clear();
    return n_prefix;
}

MG_API int mg_slot_prefill_chunk(void* ptr, int slot, const int* toks, int n, int pos0,
                                 int compute_logits, int claim_dflash) {
    if (!ptr || !toks || n <= 0) { g_err = "mg_slot_prefill_chunk: invalid args"; return -1; }
    auto* h = (MGHandle*)ptr;
    if (!h->valid_slot(slot)) { g_err = "mg_slot_prefill_chunk: invalid slot"; return -1; }
    if (pos0 < 0 || pos0 + n >= h->opt.max_ctx) {
        g_err = "mg_slot_prefill_chunk: exceeds max_ctx";
        return -1;
    }
    auto& st = h->slots[slot];
    if (pos0 == 0) {
        h->eng.reset_slot(slot);
        st.fed_toks.clear();
        if (slot == 0) h->ckpts.clear();
    }
    if ((int)st.fed_toks.size() > pos0) st.fed_toks.resize(pos0);
    st.fed_toks.insert(st.fed_toks.end(), toks, toks + n);
    const int tok = h->eng.prefill_slot(slot, toks, n, pos0, st.sp, compute_logits != 0, claim_dflash != 0);
    st.pos = pos0 + n;
    if (compute_logits) st.cur_tok = tok;
    return tok;
}

MG_API int mg_slot_prefill(void* ptr, int slot, const int* toks, int n, int claim_dflash) {
    return mg_slot_prefill_chunk(ptr, slot, toks, n, 0, 1, claim_dflash);
}

MG_API int mg_slot_extend(void* ptr, int slot, const int* toks, int n, int claim_dflash) {
    if (!ptr || !toks || n <= 0) { g_err = "mg_slot_extend: empty suffix"; return -1; }
    auto* h = (MGHandle*)ptr;
    if (!h->valid_slot(slot)) { g_err = "mg_slot_extend: invalid slot"; return -1; }
    return mg_slot_prefill_chunk(ptr, slot, toks, n, h->slots[slot].pos, 1, claim_dflash);
}

MG_API int mg_slot_decode_spec(void* ptr, int slot, int max_emit, int* out_toks, int* out_drafted,
                               int* out_prop, int* out_acc, int* out_eos) {
    if (out_prop) *out_prop = 0;
    if (out_acc) *out_acc = 0;
    if (out_eos) *out_eos = 0;
    if (!ptr || max_emit <= 0) return 0;
    auto* h = (MGHandle*)ptr;
    if (!h->valid_slot(slot)) return 0;
    auto& st = h->slots[slot];
    if (st.cur_tok < 0 || handle_is_eos(h, st.cur_tok)) {
        if (out_eos) *out_eos = 1;
        return 0;
    }
    if (st.pos >= h->opt.max_ctx) {
        if (out_eos) *out_eos = 1;
        return 0;
    }

    const int n_draft = (h->eng.slot_has_dflash(slot, st.pos) && h->max_drafts > 0)
        ? std::min({h->max_drafts, max_emit - 1, h->opt.max_ctx - st.pos - 1})
        : 0;
    if (out_prop) *out_prop = std::max(0, n_draft);

    mg::VerifyOut vo{};
    h->eng.decode_dflash_slot(slot, st.cur_tok, st.pos, n_draft, max_emit, h->eos_ids, h->n_eos, st.sp, &vo);

    for (int k = 0; k < vo.n_commit; k++) st.fed_toks.push_back(vo.committed[k]);
    st.pos += vo.n_commit;
    st.cur_tok = vo.next_tok;
    if (out_acc) *out_acc = vo.n_acc;
    if (out_eos) *out_eos = vo.hit_eos;
    for (int k = 0; k < vo.n_emit; k++) {
        out_toks[k] = vo.toks[k];
        if (out_drafted) out_drafted[k] = vo.drafted[k];
    }
    return vo.n_emit;
}

MG_API int mg_decode_batch(void* ptr, const int* slot_ids, int B, int* out_toks, int* out_eos) {
    if (!ptr || !slot_ids || B <= 0 || !out_toks) return 0;
    auto* h = (MGHandle*)ptr;
    int active_slots[64], active_toks[64], active_pos[64], active_idx[64];
    mg::SamplingParams active_sps[64];
    int n_act = 0;
    const int nB = std::min(B, 64);

    for (int i = 0; i < nB; i++) {
        out_toks[i] = -1;
        if (out_eos) out_eos[i] = 0;
        const int s = slot_ids[i];
        if (!h->valid_slot(s)) { if (out_eos) out_eos[i] = 1; continue; }
        auto& st = h->slots[s];
        if (st.cur_tok < 0 || handle_is_eos(h, st.cur_tok) || st.pos >= h->opt.max_ctx) {
            if (out_eos) out_eos[i] = 1;
            continue;
        }
        active_slots[n_act] = s;
        active_toks[n_act]  = st.cur_tok;
        active_pos[n_act]   = st.pos;
        active_sps[n_act]   = st.sp;
        active_idx[n_act]   = i;
        n_act++;
    }
    if (n_act == 0) return 0;

    int next_toks[64];
    h->eng.decode_batch(active_slots, active_toks, active_pos, n_act, active_sps, next_toks);

    for (int k = 0; k < n_act; k++) {
        const int s = active_slots[k];
        const int i = active_idx[k];
        auto& st = h->slots[s];
        st.fed_toks.push_back(st.cur_tok);
        st.pos += 1;
        st.cur_tok = next_toks[k];
        out_toks[i] = next_toks[k];
        if (out_eos) out_eos[i] = handle_is_eos(h, next_toks[k]) ? 1 : 0;
    }
    return n_act;
}

MG_API int mg_prefill(void* ptr, const int* toks, int n) {
    return mg_slot_prefill(ptr, 0, toks, n, 1);
}

MG_API int mg_extend(void* ptr, const int* toks, int n) {
    return mg_slot_extend(ptr, 0, toks, n, 1);
}

// ---- Prefix-cache checkpoints (saves 39 target SWA + 5 DFlash-2 SWA active windows; global KV stays on GPU!)
MG_API int mg_ckpt_save(void* ptr) {
    if (!ptr) { g_err = "mg_ckpt_save: null handle"; return -1; }
    try {
        auto* h = (MGHandle*)ptr;
        auto& s0 = h->slots[0];
        if (s0.pos <= 0) { g_err = "mg_ckpt_save: pos must be > 0"; return -1; }
        for (const auto& c : h->ckpts) if (c.pos == s0.pos) return c.id;
        MGCkpt c;
        c.id = h->next_ckpt_id++;
        c.pos = s0.pos;
        c.cur_tok = s0.cur_tok;
        c.fed_toks = s0.fed_toks;
        c.swa_data.resize(h->eng.ckpt_bytes(s0.pos));
        h->eng.ckpt_save(c.swa_data.data(), s0.pos, 0);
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
        auto& s0 = h->slots[0];
        auto it = std::find_if(h->ckpts.begin(), h->ckpts.end(), [&](const MGCkpt& c) { return c.id == id; });
        if (it == h->ckpts.end()) { g_err = "mg_ckpt_restore: unknown checkpoint id"; return -1; }
        if (it->pos > s0.pos) { g_err = "mg_ckpt_restore: checkpoint past current pos"; return -1; }
        h->eng.ckpt_load(it->swa_data.data(), it->pos, 0);
        const int rpos = it->pos;
        s0.pos = rpos;
        s0.cur_tok = it->cur_tok;
        s0.fed_toks = it->fed_toks;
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
        auto& s0 = h->slots[0];
        if (id <= 0) id = h->next_sess_id++;
        MGSession& s = h->sessions[id];
        s.pos = s0.pos;
        s.cur_tok = s0.cur_tok;
        s.fed_toks = s0.fed_toks;
        s.ckpts.clear();
        if (!h->ckpts.empty()) {
            std::vector<const MGCkpt*> valid;
            for (const auto& c : h->ckpts) if (c.pos <= s0.pos) valid.push_back(&c);
            std::sort(valid.begin(), valid.end(), [](const MGCkpt* a, const MGCkpt* b) { return a->pos < b->pos; });
            if (valid.size() <= 3) {
                for (const auto* c : valid) s.ckpts.push_back(*c);
            } else {
                s.ckpts.push_back(*valid.front());
                s.ckpts.push_back(*valid[valid.size() - 2]);
                s.ckpts.push_back(*valid.back());
            }
        }
        s.data.resize(h->eng.state_bytes(s0.pos));
        h->eng.state_save(s.data.data(), s0.pos, 0);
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
        auto& s0 = h->slots[0];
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
        h->eng.state_load(s.data.data(), s.pos, 0);
        s0.pos = s.pos;
        s0.cur_tok = s.cur_tok;
        s0.fed_toks = s.fed_toks;
        h->ckpts = s.ckpts;
        return s0.pos;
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
    if (id <= 0) return (long long)h->eng.state_bytes(h->slots[0].pos);
    auto it = h->sessions.find(id);
    if (it == h->sessions.end()) return 0;
    long long b = (long long)it->second.data.size();
    for (const auto& c : it->second.ckpts) b += (long long)c.swa_data.size();
    return b;
}

// Executes one DFlash-2 speculative verify (or plain single-token) decode step on slot 0.
MG_API int mg_decode_step(void* ptr, int max_emit, int* out_toks, int* out_drafted,
                          int* out_prop, int* out_acc, int* out_eos) {
    return mg_slot_decode_spec(ptr, 0, max_emit, out_toks, out_drafted, out_prop, out_acc, out_eos);
}

}  // extern "C"
