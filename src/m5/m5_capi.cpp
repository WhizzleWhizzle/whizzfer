// C API DLL wrapper for the Mistral 5 Nano engine (m5.dll / libm5.so) used by server/serve_m5.py.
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

struct M5SlotState {
    int pos = 0;
    int cur_tok = -1;
    int d1 = -1;
    float p1 = 0.f;
    int win = 0;
    int rb_slot = 0;
    bool mtp_synced = false;
    std::vector<int> fed_toks;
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

    // Per-slot decode state (slot 0 == legacy single-stream API)
    std::vector<M5SlotState> slots;

    // Prefix-cache checkpoints along slot 0 resident KV lineage
    std::vector<M5Ckpt> ckpts;
    int next_ckpt_id = 1;

    // Parked sessions in host RAM (keyed by positive integer slot id)
    std::unordered_map<int, M5Session> sessions;
    int next_sess_id = 1;

    bool valid_slot(int s) const { return s >= 0 && s < (int)slots.size(); }
};

#ifdef _WIN32
#define M5_API __declspec(dllexport)
#else
#define M5_API __attribute__((visibility("default")))
#endif

extern "C" {

// API version: 1 = initial m5_create/prefill/decode_step;
// 2 = m5_extend, m5_history, m5_sess_save/load/drop/clear/bytes, hit_eos rollback fix;
// 3 = packed FP8 KV/IK + native DSA top-2048 + m5_ckpt_save/restore/drop/clear + parked-session ckpt persistence;
// 4 = multi-slot continuous batching (max_slots, m5_max_slots, m5_slot_*, m5_decode_batch).
M5_API int m5_version() { return 4; }
M5_API const char* m5_last_error() { return g_err.c_str(); }

// Creates and loads the Mistral 5 Nano engine from "key=value" lines.
// Keys: model, ctx, max_slots, threads, quant, mtp, c12, hot, hot_split, hot_file, draft_file, draft_vocab,
//       pf_cpu_mb, max_drafts, draft_thresh, draft_joint, draft1_thresh, eos_id, dense_attn, verbose.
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
            else if (k == "max_slots") h->opt.max_slots = std::max(1, std::min(64, I()));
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
        h->slots.resize(std::max(1, h->eng.max_slots()));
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
    for (auto& st : h->slots) st = M5SlotState{};
    h->ckpts.clear();
}

M5_API int m5_max_ctx(void* ptr) {
    return ptr ? ((M5Handle*)ptr)->opt.max_ctx : 0;
}

M5_API int m5_max_slots(void* ptr) {
    return ptr ? ((M5Handle*)ptr)->eng.max_slots() : 0;
}

M5_API int m5_has_mtp(void* ptr) {
    return ptr && ((M5Handle*)ptr)->eng.has_mtp() ? 1 : 0;
}

M5_API int m5_pos(void* ptr) {
    return ptr ? ((M5Handle*)ptr)->slots[0].pos : 0;
}

M5_API int m5_cur_tok(void* ptr) {
    return ptr ? ((M5Handle*)ptr)->slots[0].cur_tok : -1;
}

M5_API int m5_history(void* ptr, int* out, int cap) {
    if (!ptr) return 0;
    auto* h = (M5Handle*)ptr;
    const auto& ft = h->slots[0].fed_toks;
    const int n = (int)ft.size();
    if (out && cap > 0 && n > 0) {
        const int c = std::min(n, cap);
        memcpy(out, ft.data(), (size_t)c * sizeof(int));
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

static int feed_tail_slot0(M5Handle* h, const int* toks, int n, int start_pos) {
    auto& st = h->slots[0];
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
    st.pos = pos;
    st.cur_tok = so.argmax[last];
    st.d1 = so.draft[last];
    st.p1 = so.draft_prob[last];
    st.win = last;
    st.rb_slot = 0;
    st.mtp_synced = h->eng.has_mtp();
    return st.cur_tok;
}

// ============================================================================
// Multi-Slot Continuous-Batching C API (v4)
// ============================================================================

M5_API void m5_slot_reset(void* ptr, int slot) {
    if (!ptr) return;
    auto* h = (M5Handle*)ptr;
    if (!h->valid_slot(slot)) return;
    h->eng.reset_slot(slot);
    h->slots[slot] = M5SlotState{};
    if (slot == 0) h->ckpts.clear();
}

M5_API int m5_slot_pos(void* ptr, int slot) {
    if (!ptr) return 0;
    auto* h = (M5Handle*)ptr;
    return h->valid_slot(slot) ? h->slots[slot].pos : 0;
}

M5_API int m5_slot_cur_tok(void* ptr, int slot) {
    if (!ptr) return -1;
    auto* h = (M5Handle*)ptr;
    return h->valid_slot(slot) ? h->slots[slot].cur_tok : -1;
}

M5_API int m5_slot_has_spec(void* ptr, int slot) {
    if (!ptr) return 0;
    auto* h = (M5Handle*)ptr;
    if (slot != 0 || !h->valid_slot(0)) return 0;
    return (h->eng.has_mtp() && h->slots[0].mtp_synced) ? 1 : 0;
}

M5_API int m5_slot_history(void* ptr, int slot, int* out, int cap) {
    if (!ptr) return 0;
    auto* h = (M5Handle*)ptr;
    if (!h->valid_slot(slot)) return 0;
    const auto& ft = h->slots[slot].fed_toks;
    const int n = (int)ft.size();
    if (out && cap > 0 && n > 0) {
        const int c = std::min(n, cap);
        memcpy(out, ft.data(), (size_t)c * sizeof(int));
    }
    return n;
}

// Exact GPU D2D shared-prefix fork (requires n_prefix == 0 or n_prefix == slot_pos(src_slot), since GDP is recurrent).
M5_API int m5_slot_fork(void* ptr, int src_slot, int dst_slot, int n_prefix) {
    if (!ptr) { g_err = "m5_slot_fork: null handle"; return -1; }
    auto* h = (M5Handle*)ptr;
    if (!h->valid_slot(src_slot) || !h->valid_slot(dst_slot)) { g_err = "m5_slot_fork: invalid slot"; return -1; }
    if (n_prefix < 0) { g_err = "m5_slot_fork: invalid n_prefix"; return -1; }
    if (n_prefix == 0) { m5_slot_reset(ptr, dst_slot); return 0; }
    if (src_slot == 0 && h->slots[0].rb_slot != 0) {
        h->eng.materialize_rb(h->slots[0].rb_slot);
        h->slots[0].rb_slot = 0;
    }
    const auto& src = h->slots[src_slot];
    if (n_prefix != src.pos) {
        g_err = "m5_slot_fork: recurrent GDP requires exact prefix match (n_prefix == src.pos)";
        return -1;
    }
    if (src_slot != dst_slot) h->eng.fork_slot(src_slot, dst_slot, n_prefix);
    auto& dst = h->slots[dst_slot];
    dst.fed_toks.assign(src.fed_toks.begin(), src.fed_toks.begin() + n_prefix);
    dst.pos = n_prefix;
    dst.cur_tok = src.cur_tok;
    dst.d1 = -1;
    dst.p1 = 0.f;
    dst.win = 0;
    dst.rb_slot = 0;
    dst.mtp_synced = (dst_slot == 0 && src_slot == 0 && src.mtp_synced);
    if (dst_slot == 0 && src_slot != 0) h->ckpts.clear();
    return n_prefix;
}

M5_API int m5_slot_prefill_chunk(void* ptr, int slot, const int* toks, int n, int pos0,
                                 int compute_logits, int claim_spec) {
    if (!ptr || !toks || n <= 0) { g_err = "m5_slot_prefill_chunk: invalid args"; return -1; }
    auto* h = (M5Handle*)ptr;
    if (!h->valid_slot(slot)) { g_err = "m5_slot_prefill_chunk: invalid slot"; return -1; }
    if (pos0 < 0 || pos0 + n >= h->opt.max_ctx) { g_err = "m5_slot_prefill_chunk: exceeds max_ctx"; return -1; }
    auto& st = h->slots[slot];
    if (pos0 == 0) {
        m5_slot_reset(ptr, slot);
    } else if (slot == 0 && st.rb_slot != 0) {
        h->eng.materialize_rb(st.rb_slot);
        st.rb_slot = 0;
    }
    if ((int)st.fed_toks.size() > pos0) st.fed_toks.resize(pos0);
    st.fed_toks.insert(st.fed_toks.end(), toks, toks + n);

    if (slot == 0 && compute_logits && claim_spec && (pos0 == 0 || st.mtp_synced)) {
        return feed_tail_slot0(h, toks, n, pos0);
    }
    const int nxt = h->eng.prefill_slot(slot, toks, n, pos0, compute_logits != 0,
                                        slot == 0 && claim_spec != 0, -1);
    st.pos = pos0 + n;
    if (compute_logits) st.cur_tok = nxt;
    st.d1 = -1;
    st.p1 = 0.f;
    st.win = 0;
    st.rb_slot = 0;
    if (slot == 0) st.mtp_synced = false;
    return compute_logits ? nxt : 0;
}

M5_API int m5_slot_prefill(void* ptr, int slot, const int* toks, int n, int claim_spec) {
    return m5_slot_prefill_chunk(ptr, slot, toks, n, 0, 1, claim_spec);
}

M5_API int m5_slot_extend(void* ptr, int slot, const int* toks, int n, int claim_spec) {
    if (!ptr || !toks || n <= 0) { g_err = "m5_slot_extend: empty suffix"; return -1; }
    auto* h = (M5Handle*)ptr;
    if (!h->valid_slot(slot)) { g_err = "m5_slot_extend: invalid slot"; return -1; }
    return m5_slot_prefill_chunk(ptr, slot, toks, n, h->slots[slot].pos, 1, claim_spec);
}

M5_API int m5_decode_batch(void* ptr, const int* slot_ids, int B, int* out_toks, int* out_eos) {
    if (!ptr || !slot_ids || B <= 0 || !out_toks) return 0;
    auto* h = (M5Handle*)ptr;
    int act_slots[64], act_toks[64], act_pos[64], act_idx[64];
    int n_act = 0;
    const int nB = std::min(B, 64);

    for (int i = 0; i < nB; i++) {
        out_toks[i] = -1;
        if (out_eos) out_eos[i] = 0;
        const int s = slot_ids[i];
        if (!h->valid_slot(s)) { if (out_eos) out_eos[i] = 1; continue; }
        auto& st = h->slots[s];
        if (s == 0 && st.rb_slot != 0) {
            h->eng.materialize_rb(st.rb_slot);
            st.rb_slot = 0;
        }
        if (st.cur_tok < 0 || st.cur_tok == h->eos_id || st.pos >= h->opt.max_ctx) {
            if (out_eos) out_eos[i] = 1;
            continue;
        }
        act_slots[n_act] = s;
        act_toks[n_act]  = st.cur_tok;
        act_pos[n_act]   = st.pos;
        act_idx[n_act]   = i;
        n_act++;
    }
    if (n_act == 0) return 0;

    int next_toks[64];
    h->eng.decode_batch(act_slots, act_toks, act_pos, n_act, next_toks);

    for (int k = 0; k < n_act; k++) {
        const int s = act_slots[k];
        const int i = act_idx[k];
        auto& st = h->slots[s];
        st.fed_toks.push_back(st.cur_tok);
        st.pos += 1;
        st.cur_tok = next_toks[k];
        st.d1 = -1;
        st.p1 = 0.f;
        st.mtp_synced = false;
        out_toks[i] = next_toks[k];
        if (out_eos) out_eos[i] = (next_toks[k] == h->eos_id) ? 1 : 0;
    }
    return n_act;
}

M5_API int m5_slot_decode_spec(void* ptr, int slot, int max_emit, int* out_toks, int* out_drafted,
                               int* out_prop, int* out_acc, int* out_eos) {
    if (out_prop) *out_prop = 0;
    if (out_acc) *out_acc = 0;
    if (out_eos) *out_eos = 0;
    if (!ptr || max_emit <= 0) return 0;
    auto* h = (M5Handle*)ptr;
    if (!h->valid_slot(slot)) return 0;
    auto& st = h->slots[slot];
    if (st.cur_tok < 0 || st.cur_tok == h->eos_id) {
        if (out_eos) *out_eos = 1;
        return 0;
    }
    if (st.pos >= h->opt.max_ctx) {
        if (out_eos) *out_eos = 1;
        return 0;
    }

    // Non-slot-0 or unsynced slot 0 -> run 1-token batched decode step cleanly
    if (slot != 0 || !st.mtp_synced) {
        int tok = -1, eos = 0;
        const int got = m5_decode_batch(ptr, &slot, 1, &tok, &eos);
        if (out_eos) *out_eos = eos;
        if (got <= 0 || tok < 0 || eos) return 0;
        out_toks[0] = tok;
        if (out_drafted) out_drafted[0] = 0;
        return 1;
    }

    const bool use_mtp = h->eng.has_mtp() && h->max_drafts > 0 && (st.pos + 2 <= h->opt.max_ctx);
    m5::StepOut so{};
    int emitted = 0;

    if (!use_mtp) {
        const int fed = st.cur_tok;
        h->eng.step(&fed, 1, st.pos, &so, nullptr, st.rb_slot ? m5::STEP_RB(st.rb_slot) : 0);
        st.fed_toks.push_back(fed);
        st.pos++;
        st.rb_slot = 0;
        st.cur_tok = so.argmax[0];
        st.d1 = so.draft[0];
        st.p1 = so.draft_prob[0];
        st.win = 0;
        if (st.cur_tok == h->eos_id) {
            if (out_eos) *out_eos = 1;
            return 0;
        }
        out_toks[0] = st.cur_tok;
        if (out_drafted) out_drafted[0] = 0;
        return 1;
    }

    int tk[4];
    tk[0] = st.cur_tok;
    int n = 1;
    if (st.d1 >= 0 && max_emit > 1 && st.p1 >= h->draft1_thresh) {
        tk[n++] = st.d1;
        int cur_d = st.d1, cur_src = st.win, cur_pos = st.pos;
        float p_joint = st.p1;
        while (n - 1 < h->max_drafts && st.pos + n + 1 <= h->opt.max_ctx && n < max_emit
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
    h->eng.step(tk, n, st.pos, &so, nullptr, (n > 1 ? m5::STEP_SHADOW : 0) | (st.rb_slot ? m5::STEP_RB(st.rb_slot) : 0));

    int acc = 0;
    bool hit_eos = false;
    while (acc < n - 1 && so.argmax[acc] == tk[acc + 1]) {
        const int tok_ok = tk[acc + 1];
        acc++;
        if (tok_ok == h->eos_id) { hit_eos = true; break; }
        out_toks[emitted] = tok_ok;
        if (out_drafted) out_drafted[emitted] = 1;
        emitted++;
        if (emitted >= max_emit) break;
    }
    if (out_acc) *out_acc = acc;
    for (int k = 0; k <= acc; k++) st.fed_toks.push_back(tk[k]);
    if (hit_eos) {
        st.pos += acc + 1;
        st.rb_slot = (acc < n - 1) ? (acc + 1) : 0;
        st.cur_tok = h->eos_id;
        st.d1 = -1;
        st.p1 = 0.f;
        st.win = acc;
        if (out_eos) *out_eos = 1;
        return emitted;
    }
    if (emitted >= max_emit) {
        st.win = acc;
        st.cur_tok = so.argmax[acc];
        st.d1 = so.draft[acc];
        st.p1 = so.draft_prob[acc];
        st.pos += acc + 1;
        st.rb_slot = (acc < n - 1) ? (acc + 1) : 0;
        return emitted;
    }
    st.win = acc;
    st.cur_tok = so.argmax[acc];
    st.d1 = so.draft[acc];
    st.p1 = so.draft_prob[acc];
    st.pos += acc + 1;
    st.rb_slot = (acc < n - 1) ? (acc + 1) : 0;
    if (st.cur_tok == h->eos_id) {
        if (out_eos) *out_eos = 1;
        return emitted;
    }
    out_toks[emitted] = st.cur_tok;
    if (out_drafted) out_drafted[emitted] = 0;
    emitted++;
    return emitted;
}

// ============================================================================
// Legacy Single-Stream C API (forwards to slot 0)
// ============================================================================

M5_API int m5_prefill(void* ptr, const int* toks, int n) {
    return m5_slot_prefill(ptr, 0, toks, n, 1);
}

M5_API int m5_extend(void* ptr, const int* toks, int n) {
    return m5_slot_extend(ptr, 0, toks, n, 1);
}

M5_API int m5_ckpt_save(void* ptr) {
    if (!ptr) { g_err = "m5_ckpt_save: null handle"; return -1; }
    try {
        auto* h = (M5Handle*)ptr;
        auto& st = h->slots[0];
        if (st.pos <= 0) { g_err = "m5_ckpt_save: pos must be > 0"; return -1; }
        for (const auto& c : h->ckpts) if (c.pos == st.pos) return c.id;
        if (st.rb_slot != 0) {
            h->eng.materialize_rb(st.rb_slot);
            st.rb_slot = 0;
        }
        M5Ckpt c;
        c.id = h->next_ckpt_id++;
        c.pos = st.pos;
        c.cur_tok = st.cur_tok;
        c.d1 = st.d1;
        c.p1 = st.p1;
        c.win = st.win;
        c.fed_toks = st.fed_toks;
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
        auto& st = h->slots[0];
        auto it = std::find_if(h->ckpts.begin(), h->ckpts.end(), [&](const M5Ckpt& c) { return c.id == id; });
        if (it == h->ckpts.end()) { g_err = "m5_ckpt_restore: unknown checkpoint id"; return -1; }
        if (it->pos > st.pos) { g_err = "m5_ckpt_restore: checkpoint past current pos"; return -1; }
        h->eng.gdp_state_load(it->gdp_data.data());
        const int rpos = it->pos;
        st.pos = rpos;
        st.cur_tok = it->cur_tok;
        st.d1 = -1;
        st.p1 = 0.f;
        st.win = 0;
        st.rb_slot = 0;
        st.mtp_synced = h->eng.has_mtp();
        st.fed_toks = it->fed_toks;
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

M5_API int m5_sess_save(void* ptr, int id) {
    if (!ptr) { g_err = "m5_sess_save: null handle"; return -1; }
    try {
        auto* h = (M5Handle*)ptr;
        auto& st = h->slots[0];
        if (st.rb_slot != 0) {
            h->eng.materialize_rb(st.rb_slot);
            st.rb_slot = 0;
        }
        if (id <= 0) id = h->next_sess_id++;
        M5Session& s = h->sessions[id];
        s.pos = st.pos;
        s.cur_tok = st.cur_tok;
        s.d1 = st.d1;
        s.p1 = st.p1;
        s.win = st.win;
        s.fed_toks = st.fed_toks;
        s.ckpts.clear();
        if (!h->ckpts.empty()) {
            std::vector<const M5Ckpt*> valid;
            for (const auto& c : h->ckpts) if (c.pos <= st.pos) valid.push_back(&c);
            std::sort(valid.begin(), valid.end(), [](const M5Ckpt* a, const M5Ckpt* b) { return a->pos < b->pos; });
            if (valid.size() <= 3) {
                for (const auto* c : valid) s.ckpts.push_back(*c);
            } else {
                s.ckpts.push_back(*valid.front());
                s.ckpts.push_back(*valid[valid.size() - 2]);
                s.ckpts.push_back(*valid.back());
            }
        }
        s.data.resize(h->eng.state_bytes(st.pos));
        h->eng.state_save(s.data.data(), st.pos);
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
        auto& st = h->slots[0];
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
        st.pos = s.pos;
        st.cur_tok = s.cur_tok;
        st.d1 = s.d1;
        st.p1 = s.p1;
        st.win = s.win;
        st.rb_slot = 0;
        st.mtp_synced = h->eng.has_mtp();
        st.fed_toks = s.fed_toks;
        h->ckpts = s.ckpts;
        return st.pos;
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
    if (id <= 0) return (long long)h->eng.state_bytes(h->slots[0].pos);
    auto it = h->sessions.find(id);
    if (it == h->sessions.end()) return 0;
    long long b = (long long)it->second.data.size();
    for (const auto& c : it->second.ckpts) b += (long long)c.gdp_data.size();
    return b;
}

M5_API int m5_decode_step(void* ptr, int max_emit, int* out_toks, int* out_drafted,
                          int* out_prop, int* out_acc, int* out_eos) {
    return m5_slot_decode_spec(ptr, 0, max_emit, out_toks, out_drafted, out_prop, out_acc, out_eos);
}

}  // extern "C"
