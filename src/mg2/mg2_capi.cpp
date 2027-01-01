// Drop-in C API DLL wrapper for Whizzfer mg2 (mg2.dll / libmg2.so), compatible with server/serve_mg.py!
// Supports ALL mg.dll exports PLUS:
//   - mg_set_lora_scale(ptr, mult)  : zero-reload hot-toggle of S2S-OPSD r=16 LoRA (0.0=Base, 1.0=S2S-OPSD)
//   - mg_set_tree_width(ptr, width) : live switch between M=16, 24, 32 speculative tree verify
//   - mg_has_lora(ptr) / mg_has_vision(ptr)
//   - mg_encode_image_rgb(ptr, rgb, h, w, out_bf16, cap_tokens)
//   - mg_prefill_mm(ptr, toks, n, vis_bf16, n_vis)
#include "mg2_engine.h"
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

struct MG2Ckpt {
    int id = 0;
    int pos = 0;
    int cur_tok = -1;
    std::vector<int> fed_toks;
    std::vector<uint8_t> swa_data;
};

struct MG2Session {
    int pos = 0;
    int cur_tok = -1;
    std::vector<int> fed_toks;
    std::vector<uint8_t> data;
    std::vector<MG2Ckpt> ckpts;
};

struct MG2Slot {
    int pos = 0;
    int cur_tok = -1;
    std::vector<int> fed_toks;
    mg2::SamplingParams sp{};
};

struct MG2Handle {
    mg2::Engine eng;
    mg2::Options opt;
    mg2::SamplingParams sp;
    int max_drafts = 15;
    int eos_ids[4] = {200001, 200008, -1, -1};
    int n_eos = 2;

    std::vector<MG2Slot> slots;  // slot 0 mirrors legacy single-stream pos/cur_tok/fed_toks!

    std::vector<MG2Ckpt> ckpts;
    int next_ckpt_id = 1;

    std::unordered_map<int, MG2Session> sessions;
    int next_sess_id = 1;

    MG2Slot* get_slot(int s) {
        if (s < 0 || s >= (int)slots.size()) return nullptr;
        return &slots[s];
    }
    const MG2Slot* get_slot(int s) const {
        if (s < 0 || s >= (int)slots.size()) return nullptr;
        return &slots[s];
    }
};

static inline bool handle_is_eos(const MG2Handle* h, int tok) {
    for (int i = 0; i < h->n_eos; ++i) if (tok == h->eos_ids[i]) return true;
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

// Keys: model, draft, lora, lora_scale, ctx, max_slots, kv (tq3|q4|fp16), swa_q8, dflash, use_1b_head, screen_r,
//       tree_width, suffix, tap_shift, u_scale, fast_norm, pf_chunk, graphs, max_drafts,
//       temperature, top_p, top_k, seed, eos_ids, verbose.
MG_API void* mg_create(const char* kv_text) {
    try {
        auto* h = new MG2Handle();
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
            else if (k == "lora") h->opt.lora_path = v;
            else if (k == "lora_scale") h->opt.lora_scale = F();
            else if (k == "ctx") h->opt.max_ctx = I();
            else if (k == "max_slots") h->opt.max_slots = I();
            else if (k == "gpu") h->opt.gpu = I();
            else if (k == "alias_layers") h->opt.alias_layers = I();
            else if (k == "kv") {
                if (v == "tq3") h->opt.kv_mode = 0;
                else if (v == "q4") h->opt.kv_mode = 1;
                else if (v == "fp16") h->opt.kv_mode = 2;
            }
            else if (k == "kv_fp4") h->opt.kv_mode = B() ? 0 : 2;  // compat with serve_mg.py -> uses TQ3!
            else if (k == "swa_q8") h->opt.swa_q8 = B();
            else if (k == "dflash") h->opt.use_dflash = B();
            else if (k == "use_1b_head") h->opt.use_1b_head = B();
            else if (k == "screen_r") h->opt.screen_blocks = I();
            else if (k == "tree_width") h->opt.tree_width = I();
            else if (k == "suffix") h->opt.use_suffix = B();
            else if (k == "tap_shift") h->opt.tap_shift = I();
            else if (k == "u_scale" || k == "df_softcap_mode") h->opt.u_scale_mode = I();
            else if (k == "fast_norm") h->opt.fast_norm = B();
            else if (k == "pf_chunk") h->opt.pf_chunk = I();
            else if (k == "graphs") h->opt.use_graphs = B();
            else if (k == "max_drafts") h->max_drafts = std::max(0, std::min(31, I()));
            else if (k == "temperature") h->sp.temperature = F();
            else if (k == "greedy_beta" || k == "beta") h->opt.greedy_beta = F();
            else if (k == "top_p") h->sp.top_p = F();
            else if (k == "top_k") h->sp.top_k = I();
            else if (k == "seed") h->sp.seed = (uint32_t)std::stoul(v);
            else if (k == "verbose") h->opt.verbose = I();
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
        const int nsl = std::max(1, h->eng.max_slots());
        h->slots.resize(nsl);
        for (int i = 0; i < nsl; ++i) {
            h->slots[i].sp = h->sp;
            h->eng.set_slot_seed(i, h->sp.seed + (uint32_t)i * 2654435761u);
        }
        g_err.clear();
        return h;
    } catch (const std::exception& e) {
        g_err = e.what();
        return nullptr;
    }
}

MG_API void mg_destroy(void* ptr) {
    if (!ptr) return;
    auto* h = (MG2Handle*)ptr;
    h->eng.unload();
    delete h;
}

MG_API void mg_reset(void* ptr) {
    if (!ptr) return;
    auto* h = (MG2Handle*)ptr;
    h->eng.reset();
    for (auto& s : h->slots) { s.pos = 0; s.cur_tok = -1; s.fed_toks.clear(); }
    h->ckpts.clear();
}

MG_API int mg_max_ctx(void* ptr) { return ptr ? ((MG2Handle*)ptr)->eng.max_ctx() : 0; }
MG_API int mg_max_slots(void* ptr) { return ptr ? ((MG2Handle*)ptr)->eng.max_slots() : 0; }
MG_API int mg_has_dflash(void* ptr) { return (ptr && ((MG2Handle*)ptr)->eng.has_dflash()) ? 1 : 0; }
MG_API int mg_has_lora(void* ptr) { return (ptr && ((MG2Handle*)ptr)->eng.has_lora()) ? 1 : 0; }
MG_API int mg_has_vision(void* ptr) { return (ptr && ((MG2Handle*)ptr)->eng.info().has_vision) ? 1 : 0; }
MG_API int mg_split_layer(void* ptr) { return ptr ? 52 : 0; }  // single-GPU 52/52 layers!
MG_API int mg_pos(void* ptr) { return (ptr && !((MG2Handle*)ptr)->slots.empty()) ? ((MG2Handle*)ptr)->slots[0].pos : 0; }
MG_API int mg_cur_tok(void* ptr) { return (ptr && !((MG2Handle*)ptr)->slots.empty()) ? ((MG2Handle*)ptr)->slots[0].cur_tok : -1; }

MG_API int mg_history(void* ptr, int* out, int cap) {
    if (!ptr) return 0;
    auto* h = (MG2Handle*)ptr;
    if (h->slots.empty()) return 0;
    const auto& ft = h->slots[0].fed_toks;
    const int n = (int)ft.size();
    if (out && cap > 0 && n > 0) {
        const int c = std::min(n, cap);
        std::memcpy(out, ft.data(), (size_t)c * sizeof(int));
    }
    return n;
}

MG_API void mg_set_draft(void* ptr, int max_drafts) {
    if (!ptr) return;
    auto* h = (MG2Handle*)ptr;
    h->max_drafts = std::max(0, std::min(31, max_drafts));
    h->eng.set_tree_width(h->max_drafts <= 0 ? 1 : h->opt.tree_width);
}

MG_API void mg_set_tree_width(void* ptr, int width) {
    if (!ptr) return;
    auto* h = (MG2Handle*)ptr;
    h->opt.tree_width = width;
    h->eng.set_tree_width(width);
}

MG_API void mg_set_lora_scale(void* ptr, float mult) {
    if (!ptr) return;
    ((MG2Handle*)ptr)->eng.set_lora_scale(mult);
}

MG_API void mg_set_sampling(void* ptr, float temperature, float top_p, int top_k, uint32_t seed) {
    if (!ptr) return;
    auto* h = (MG2Handle*)ptr;
    h->sp.temperature = temperature;
    h->sp.top_p = top_p;
    h->sp.top_k = top_k;
    h->sp.seed = seed;
    h->eng.set_seed(seed);
    if (!h->slots.empty()) {
        h->slots[0].sp = h->sp;
        h->eng.set_slot_seed(0, seed);
    }
}

// ---- Multi-slot Continuous-Batching API (version 3)

MG_API void mg_slot_reset(void* ptr, int slot) {
    if (!ptr) return;
    auto* h = (MG2Handle*)ptr;
    auto* s = h->get_slot(slot);
    if (!s) return;
    h->eng.reset_slot(slot);
    s->pos = 0;
    s->cur_tok = -1;
    s->fed_toks.clear();
    if (slot == 0) h->ckpts.clear();
}

MG_API int mg_slot_pos(void* ptr, int slot) {
    if (!ptr) return 0;
    auto* s = ((MG2Handle*)ptr)->get_slot(slot);
    return s ? s->pos : 0;
}

MG_API int mg_slot_cur_tok(void* ptr, int slot) {
    if (!ptr) return -1;
    auto* s = ((MG2Handle*)ptr)->get_slot(slot);
    return s ? s->cur_tok : -1;
}

MG_API int mg_slot_has_dflash(void* ptr, int slot) {
    if (!ptr) return 0;
    auto* h = (MG2Handle*)ptr;
    auto* s = h->get_slot(slot);
    if (!s) return 0;
    return h->eng.slot_has_dflash(slot, s->pos) ? 1 : 0;
}

MG_API int mg_slot_history(void* ptr, int slot, int* out, int cap) {
    if (!ptr) return 0;
    auto* s = ((MG2Handle*)ptr)->get_slot(slot);
    if (!s) return 0;
    const int n = (int)s->fed_toks.size();
    if (out && cap > 0 && n > 0) {
        const int c = std::min(n, cap);
        std::memcpy(out, s->fed_toks.data(), (size_t)c * sizeof(int));
    }
    return n;
}

MG_API void mg_slot_set_sampling(void* ptr, int slot, float temperature, float top_p, int top_k, uint32_t seed) {
    if (!ptr) return;
    auto* h = (MG2Handle*)ptr;
    auto* s = h->get_slot(slot);
    if (!s) return;
    s->sp.temperature = temperature;
    s->sp.top_p = top_p;
    s->sp.top_k = top_k;
    s->sp.seed = seed;
    h->eng.set_slot_seed(slot, seed);
}

MG_API int mg_slot_fork(void* ptr, int src_slot, int dst_slot, int n_prefix) {
    if (!ptr) { g_err = "mg_slot_fork: null handle"; return -1; }
    auto* h = (MG2Handle*)ptr;
    auto* src = h->get_slot(src_slot);
    auto* dst = h->get_slot(dst_slot);
    if (!src || !dst) { g_err = "mg_slot_fork: invalid slot"; return -1; }
    if (n_prefix < 0 || n_prefix > src->pos || n_prefix > (int)src->fed_toks.size()) {
        g_err = "mg_slot_fork: n_prefix out of range";
        return -1;
    }
    // Verify SWA-2048 ring [max(0, n_prefix - 2048) .. n_prefix) has not been overwritten by src->pos!
    if (n_prefix > 0) {
        const int oldest_needed = std::max(0, n_prefix - 2048);
        if (src->pos > oldest_needed + 2336) {
            g_err = "mg_slot_fork: SWA ring at n_prefix was overwritten";
            return -1;
        }
    }
    if (!h->eng.fork_slot(src_slot, dst_slot, n_prefix)) {
        g_err = "mg_slot_fork: GPU fork failed";
        return -1;
    }
    dst->fed_toks.assign(src->fed_toks.begin(), src->fed_toks.begin() + n_prefix);
    dst->pos = n_prefix;
    dst->cur_tok = (n_prefix == src->pos) ? src->cur_tok : -1;
    if (dst_slot == 0) h->ckpts.clear();
    return n_prefix;
}

MG_API int mg_slot_prefill_chunk(void* ptr, int slot, const int* toks, int n, int pos0,
                                 int compute_logits, int claim_dflash) {
    if (!ptr || !toks || n <= 0) { g_err = "mg_slot_prefill_chunk: invalid args"; return -1; }
    auto* h = (MG2Handle*)ptr;
    auto* s = h->get_slot(slot);
    if (!s) { g_err = "mg_slot_prefill_chunk: invalid slot"; return -1; }
    if (pos0 < 0 || pos0 + n >= h->opt.max_ctx) { g_err = "prompt length exceeds max_ctx"; return -1; }
    if (pos0 == 0) {
        h->eng.reset_slot(slot);
        s->fed_toks.clear();
        s->pos = 0;
        s->cur_tok = -1;
        if (slot == 0) h->ckpts.clear();
    } else if (pos0 < (int)s->fed_toks.size()) {
        s->fed_toks.resize(pos0);
    }
    s->fed_toks.insert(s->fed_toks.end(), toks, toks + n);
    const int first = h->eng.prefill_slot(slot, toks, n, pos0, s->sp, claim_dflash != 0, compute_logits != 0);
    s->pos = pos0 + n;
    if (compute_logits) s->cur_tok = first;
    return compute_logits ? first : 0;
}

MG_API int mg_slot_prefill(void* ptr, int slot, const int* toks, int n, int claim_dflash) {
    return mg_slot_prefill_chunk(ptr, slot, toks, n, 0, 1, claim_dflash);
}

MG_API int mg_slot_extend(void* ptr, int slot, const int* toks, int n, int claim_dflash) {
    if (!ptr) { g_err = "mg_slot_extend: null handle"; return -1; }
    auto* h = (MG2Handle*)ptr;
    auto* s = h->get_slot(slot);
    if (!s) { g_err = "mg_slot_extend: invalid slot"; return -1; }
    return mg_slot_prefill_chunk(ptr, slot, toks, n, s->pos, 1, claim_dflash);
}

MG_API int mg_slot_prefill_mm(void* ptr, int slot, const int* toks, int n,
                              const uint16_t* vis_bf16, int n_vis, int claim_dflash) {
    if (!ptr || !toks || n <= 0) { g_err = "mg_slot_prefill_mm: empty prompt"; return -1; }
    auto* h = (MG2Handle*)ptr;
    auto* s = h->get_slot(slot);
    if (!s) { g_err = "mg_slot_prefill_mm: invalid slot"; return -1; }
    if (n >= h->opt.max_ctx) { g_err = "prompt length exceeds max_ctx"; return -1; }
    h->eng.reset_slot(slot);
    if (slot == 0) h->ckpts.clear();
    s->fed_toks.assign(toks, toks + n);
    const int first = h->eng.prefill_multimodal_slot(slot, toks, n, vis_bf16, n_vis, 0, s->sp, claim_dflash != 0, true);
    s->pos = n;
    s->cur_tok = first;
    return first;
}

MG_API int mg_slot_decode_spec(void* ptr, int slot, int max_emit, int* out_toks, int* out_drafted,
                               int* out_prop, int* out_acc, int* out_eos) {
    if (out_prop) *out_prop = 0;
    if (out_acc) *out_acc = 0;
    if (out_eos) *out_eos = 0;
    if (!ptr || max_emit <= 0) return 0;
    auto* h = (MG2Handle*)ptr;
    auto* s = h->get_slot(slot);
    if (!s) return 0;
    if (s->cur_tok < 0 || handle_is_eos(h, s->cur_tok) || s->pos >= h->opt.max_ctx) {
        if (out_eos) *out_eos = 1;
        return 0;
    }

    const int use_spec = (h->eng.slot_has_dflash(slot, s->pos) && h->max_drafts > 0 && max_emit > 1) ? 1 : 0;
    if (out_prop) *out_prop = use_spec ? std::min({h->max_drafts, max_emit - 1, h->opt.max_ctx - s->pos - 1}) : 0;

    mg2::VerifyOut vo{};
    h->eng.decode_spec_slot(slot, s->cur_tok, s->pos, std::min(32, max_emit), h->eos_ids, h->n_eos, s->sp, &vo);

    for (int k = 0; k < vo.n_commit; ++k) s->fed_toks.push_back(vo.committed[k]);
    s->pos += vo.n_commit;
    s->cur_tok = vo.next_tok;
    if (out_acc) *out_acc = vo.n_acc;
    if (out_eos) *out_eos = vo.hit_eos;
    for (int k = 0; k < vo.n_emit; ++k) {
        out_toks[k] = vo.toks[k];
        if (out_drafted) out_drafted[k] = vo.drafted[k];
    }
    return vo.n_emit;
}

MG_API int mg_decode_batch(void* ptr, const int* slot_ids, int B, int* out_toks, int* out_eos) {
    if (!ptr || !slot_ids || B <= 0 || B > 64) { g_err = "mg_decode_batch: invalid args"; return -1; }
    auto* h = (MG2Handle*)ptr;
    int toks[64], positions[64];
    mg2::SamplingParams sps[64];
    for (int i = 0; i < B; ++i) {
        auto* s = h->get_slot(slot_ids[i]);
        if (!s || s->cur_tok < 0 || s->pos >= h->opt.max_ctx) {
            g_err = "mg_decode_batch: slot not ready or at max_ctx";
            return -1;
        }
        toks[i] = s->cur_tok;
        positions[i] = s->pos;
        sps[i] = s->sp;
    }
    int next_toks[64] = {};
    if (!h->eng.decode_batch(slot_ids, toks, positions, B, sps, next_toks)) {
        g_err = "mg_decode_batch: engine forward failed";
        return -1;
    }
    for (int i = 0; i < B; ++i) {
        auto* s = h->get_slot(slot_ids[i]);
        s->fed_toks.push_back(toks[i]);
        s->pos += 1;
        s->cur_tok = next_toks[i];
        if (out_toks) out_toks[i] = next_toks[i];
        if (out_eos) out_eos[i] = handle_is_eos(h, next_toks[i]) ? 1 : 0;
    }
    return B;
}

// ---- Legacy Single-Stream API (forwards to slot 0)

MG_API int mg_prefill(void* ptr, const int* toks, int n) {
    return mg_slot_prefill(ptr, 0, toks, n, 1);
}

MG_API int mg_extend(void* ptr, const int* toks, int n) {
    return mg_slot_extend(ptr, 0, toks, n, 1);
}

MG_API int mg_encode_image_rgb(void* ptr, const uint8_t* rgb, int height, int width,
                               uint16_t* out_bf16, int cap_tokens) {
    if (!ptr || !rgb) { g_err = "mg_encode_image_rgb: null arg"; return -1; }
    auto* h = (MG2Handle*)ptr;
    std::vector<uint16_t> buf;
    int n_tok = 0;
    std::string err;
    if (!h->eng.encode_image_rgb(rgb, height, width, &buf, &n_tok, &err)) {
        g_err = err;
        return -1;
    }
    if (out_bf16 && cap_tokens >= n_tok) {
        std::memcpy(out_bf16, buf.data(), buf.size() * sizeof(uint16_t));
    }
    return n_tok;
}

MG_API int mg_prefill_mm(void* ptr, const int* toks, int n, const uint16_t* vis_bf16, int n_vis) {
    return mg_slot_prefill_mm(ptr, 0, toks, n, vis_bf16, n_vis, 1);
}

MG_API int mg_ckpt_save(void* ptr) {
    if (!ptr) { g_err = "mg_ckpt_save: null handle"; return -1; }
    try {
        auto* h = (MG2Handle*)ptr;
        auto& s0 = h->slots[0];
        if (s0.pos <= 0) { g_err = "mg_ckpt_save: pos must be > 0"; return -1; }
        for (const auto& c : h->ckpts) if (c.pos == s0.pos) return c.id;
        MG2Ckpt c;
        c.id = h->next_ckpt_id++;
        c.pos = s0.pos;
        c.cur_tok = s0.cur_tok;
        c.fed_toks = s0.fed_toks;
        c.swa_data.resize(h->eng.ckpt_bytes(s0.pos));
        h->eng.ckpt_save_slot(0, c.swa_data.data(), s0.pos);
        const int id = c.id;
        h->ckpts.push_back(std::move(c));
        return id;
    } catch (const std::exception& e) { g_err = e.what(); return -1; }
}

MG_API int mg_ckpt_restore(void* ptr, int id) {
    if (!ptr) { g_err = "mg_ckpt_restore: null handle"; return -1; }
    try {
        auto* h = (MG2Handle*)ptr;
        auto& s0 = h->slots[0];
        auto it = std::find_if(h->ckpts.begin(), h->ckpts.end(), [&](const MG2Ckpt& c) { return c.id == id; });
        if (it == h->ckpts.end()) { g_err = "mg_ckpt_restore: unknown checkpoint id"; return -1; }
        if (it->pos > s0.pos) { g_err = "mg_ckpt_restore: checkpoint past current pos"; return -1; }
        h->eng.ckpt_load_slot(0, it->swa_data.data(), it->pos);
        const int rpos = it->pos;
        s0.pos = rpos;
        s0.cur_tok = it->cur_tok;
        s0.fed_toks = it->fed_toks;
        h->ckpts.erase(std::remove_if(h->ckpts.begin(), h->ckpts.end(), [&](const MG2Ckpt& c) { return c.pos > rpos; }),
                       h->ckpts.end());
        return rpos;
    } catch (const std::exception& e) { g_err = e.what(); return -1; }
}

MG_API void mg_ckpt_drop(void* ptr, int id) {
    if (!ptr) return;
    auto* h = (MG2Handle*)ptr;
    h->ckpts.erase(std::remove_if(h->ckpts.begin(), h->ckpts.end(), [&](const MG2Ckpt& c) { return c.id == id; }),
                   h->ckpts.end());
}

MG_API void mg_ckpt_clear(void* ptr) {
    if (ptr) ((MG2Handle*)ptr)->ckpts.clear();
}

MG_API int mg_sess_save(void* ptr, int id) {
    if (!ptr) { g_err = "mg_sess_save: null handle"; return -1; }
    try {
        auto* h = (MG2Handle*)ptr;
        auto& s0 = h->slots[0];
        if (id <= 0) id = h->next_sess_id++;
        MG2Session& s = h->sessions[id];
        s.pos = s0.pos;
        s.cur_tok = s0.cur_tok;
        s.fed_toks = s0.fed_toks;
        s.ckpts = h->ckpts;
        s.data.resize(h->eng.state_bytes(s0.pos));
        h->eng.state_save_slot(0, s.data.data(), s0.pos);
        return id;
    } catch (const std::exception& e) { g_err = e.what(); return -1; }
}

MG_API int mg_sess_load(void* ptr, int id) {
    if (!ptr) { g_err = "mg_sess_load: null handle"; return -1; }
    try {
        auto* h = (MG2Handle*)ptr;
        auto& s0 = h->slots[0];
        auto it = h->sessions.find(id);
        if (it == h->sessions.end()) { g_err = "mg_sess_load: unknown session id"; return -1; }
        const MG2Session& s = it->second;
        if (s.pos < 0 || s.pos > h->opt.max_ctx || s.data.size() != h->eng.state_bytes(s.pos)) {
            g_err = "mg_sess_load: corrupted session snapshot";
            return -1;
        }
        h->eng.state_load_slot(0, s.data.data(), s.pos);
        s0.pos = s.pos;
        s0.cur_tok = s.cur_tok;
        s0.fed_toks = s.fed_toks;
        h->ckpts = s.ckpts;
        return s0.pos;
    } catch (const std::exception& e) { g_err = e.what(); return -1; }
}

MG_API void mg_sess_drop(void* ptr, int id) { if (ptr) ((MG2Handle*)ptr)->sessions.erase(id); }
MG_API void mg_sess_clear(void* ptr) { if (ptr) ((MG2Handle*)ptr)->sessions.clear(); }

MG_API long long mg_sess_bytes(void* ptr, int id) {
    if (!ptr) return 0;
    auto* h = (MG2Handle*)ptr;
    if (id <= 0) return (long long)h->eng.state_bytes(h->slots[0].pos);
    auto it = h->sessions.find(id);
    if (it == h->sessions.end()) return 0;
    long long b = (long long)it->second.data.size();
    for (const auto& c : it->second.ckpts) b += (long long)c.swa_data.size();
    return b;
}

MG_API int mg_decode_step(void* ptr, int max_emit, int* out_toks, int* out_drafted,
                          int* out_prop, int* out_acc, int* out_eos) {
    return mg_slot_decode_spec(ptr, 0, max_emit, out_toks, out_drafted, out_prop, out_acc, out_eos);
}

}  // extern "C"
