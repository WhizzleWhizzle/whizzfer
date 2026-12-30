// C API for the Python server (ctypes).
#include "engine.h"
#include "vision.h"

#include <cstdio>
#include <exception>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

static std::string g_err;  // the last create error (mdl_last_error)

#ifdef _WIN32
#define MDL_API __declspec(dllexport)
#else
#define MDL_API __attribute__((visibility("default")))
#endif

extern "C" {

// API version: 5 = mdl_create_kv, mdl_last_error, mdl_version; 6 = mdl_sample_set; 7 = the draft_ids key;
// 8 = images: the mmproj key, mdl_vision_cell, mdl_encode_image, mdl_prefill_mm, mdl_vision_* (encoder alone);
// 9 = prefix-cache checkpoints: mdl_ckpt_save, mdl_ckpt_restore, mdl_ckpt_drop, mdl_ckpt_clear;
// 10 = multi-session KV/state store: mdl_sess_save, mdl_sess_load, mdl_sess_drop, mdl_sess_clear, mdl_sess_bytes;
// 11 = single-GPU A100 + multi-slot continuous batching: max_slots key, mdl_max_slots, mdl_slot_*, mdl_decode_batch
MDL_API int mdl_version() { return 11; }
MDL_API const char* mdl_last_error() { return g_err.c_str(); }

// Creates the engine from "key=value" lines (unknown keys are an error). Keys: model, ngram, ctx, split, graphs,
// gpu0, gpu1, prefill_chunk, mtp (load the MTP head), spec_k (most drafts a step, 1..7), draft_vocab, p_draft,
// p_verify, spec_cond, dedup, hot_list, hot_mb, kv8, pool16, verbose, draft_ids (a file of token ids: the drafts score
// those, at most draft_vocab of them; version >= 7), mmproj (the vision encoder GGUF; version >= 8). Booleans: 0/1.
// Null on failure (mdl_last_error).
MDL_API void* mdl_create_kv(const char* text) {
    try {
        EngineConfig c;
        std::istringstream in(text ? text : "");
        std::string line;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty() || line[0] == '#') continue;
            const size_t eq = line.find('=');
            if (eq == std::string::npos) throw std::runtime_error("bad setting line: " + line);
            const std::string k = line.substr(0, eq), v = line.substr(eq + 1);
            auto I = [&]() { return std::stoi(v); };
            auto F = [&]() { return std::stof(v); };
            auto B = [&]() { return v == "1" || v == "true"; };
            if (k == "model") c.trunk_path = v;
            else if (k == "ngram") c.engram_path = v;
            else if (k == "ctx") c.max_ctx = I();
            else if (k == "max_slots") c.max_slots = I();
            else if (k == "split") c.split_layer = I();
            else if (k == "graphs") c.use_graphs = B();
            else if (k == "gpu0") c.dev0 = I();
            else if (k == "gpu1") c.dev1 = I();
            else if (k == "prefill_chunk") c.prefill_chunk = I();
            else if (k == "mtp") c.mtp = B();
            else if (k == "spec_k") c.spec_k = I();
            else if (k == "draft_vocab") c.draft_vocab = I();
            else if (k == "draft_ids") c.draft_ids = v;
            else if (k == "p_draft") c.spec_p_draft = F();
            else if (k == "p_verify") c.spec_p_verify = F();
            else if (k == "spec_cond") c.spec_cond = B();
            else if (k == "dedup") c.moe_dedup = I();
            else if (k == "hot_list") c.hot_path = v;
            else if (k == "hot_mb") c.hot_mb = I();
            else if (k == "kv8") c.kv8 = B();
            else if (k == "pool16") c.pool16 = B();
            else if (k == "verbose") c.verbose = B();
            else if (k == "mmproj") c.mmproj = v;
            else throw std::runtime_error("unknown setting: " + k);
        }
        if (c.trunk_path.empty() || c.engram_path.empty()) throw std::runtime_error("model and ngram paths are needed");
        if (c.dev0 < 0) throw std::runtime_error("gpu0 must be >= 0");
        if (!c.hot_path.empty() && c.hot_mb > 0) c.moe_dedup = 1;  // hot experts run on the dedup kernels
        g_err.clear();
        return new Engine(c);
    } catch (const std::exception& e) {
        g_err = e.what();
        fprintf(stderr, "mdl_create_kv: %s\n", e.what());
        return nullptr;
    }
}

MDL_API void* mdl_create(const char* trunk, const char* engram, int max_ctx, int split_layer, int use_graphs) {
    try {
        EngineConfig c;
        c.trunk_path = trunk;
        c.engram_path = engram;
        c.max_ctx = max_ctx;
        c.split_layer = split_layer;
        c.use_graphs = use_graphs != 0;
        return new Engine(c);
    } catch (const std::exception& e) {
        fprintf(stderr, "mdl_create: %s\n", e.what());
        return nullptr;
    }
}
// with the MTP head for speculative decoding: spec_k drafts per step (0: no MTP), draft_vocab (0: all ids)
MDL_API void* mdl_create2(const char* trunk, const char* engram, int max_ctx, int split_layer, int use_graphs,
                                        int spec_k, int draft_vocab) {
    try {
        EngineConfig c;
        c.trunk_path = trunk;
        c.engram_path = engram;
        c.max_ctx = max_ctx;
        c.split_layer = split_layer;
        c.use_graphs = use_graphs != 0;
        c.mtp = spec_k > 0;
        if (spec_k > 0) c.spec_k = spec_k;
        c.draft_vocab = draft_vocab;
        return new Engine(c);
    } catch (const std::exception& e) {
        fprintf(stderr, "mdl_create2: %s\n", e.what());
        return nullptr;
    }
}
// mdl_create2 plus: confidence thresholds of the draft length (p_draft, p_verify; 0: fixed spec_k drafts), dedup MoE
// kernels (moe_dedup: 0 off, 1 full, 2 verify gate/up only), hot experts (hot_path may be null or empty; hot_mb: budget in MiB, 0: none)
MDL_API void* mdl_create3(const char* trunk, const char* engram, int max_ctx, int split_layer, int use_graphs,
                                        int spec_k, int draft_vocab, float p_draft, float p_verify, int moe_dedup,
                                        const char* hot_path, int hot_mb) {
    try {
        EngineConfig c;
        c.trunk_path = trunk;
        c.engram_path = engram;
        c.max_ctx = max_ctx;
        c.split_layer = split_layer;
        c.use_graphs = use_graphs != 0;
        c.mtp = spec_k > 0;
        if (spec_k > 0) c.spec_k = spec_k;
        c.draft_vocab = draft_vocab;
        c.spec_p_draft = p_draft;
        c.spec_p_verify = p_verify;
        c.moe_dedup = moe_dedup;
        if (hot_path && *hot_path && hot_mb > 0) { c.hot_path = hot_path; c.hot_mb = hot_mb; c.moe_dedup = 1; }
        return new Engine(c);
    } catch (const std::exception& e) {
        fprintf(stderr, "mdl_create3: %s\n", e.what());
        return nullptr;
    }
}
// mdl_create3 plus long-context options: flags bit 0 = int8 attention cache (kv8), bit 1 = fp16 pooled indexer keys
// (pool16); prefill_chunk = tokens per prefill chunk, which also sizes the prefill buffers (0: 1024)
MDL_API void* mdl_create4(const char* trunk, const char* engram, int max_ctx, int split_layer, int use_graphs,
                                        int spec_k, int draft_vocab, float p_draft, float p_verify, int moe_dedup,
                                        const char* hot_path, int hot_mb, int flags, int prefill_chunk) {
    try {
        EngineConfig c;
        c.trunk_path = trunk;
        c.engram_path = engram;
        c.max_ctx = max_ctx;
        c.split_layer = split_layer;
        c.use_graphs = use_graphs != 0;
        c.mtp = spec_k > 0;
        if (spec_k > 0) c.spec_k = spec_k;
        c.draft_vocab = draft_vocab;
        c.spec_p_draft = p_draft;
        c.spec_p_verify = p_verify;
        c.moe_dedup = moe_dedup;
        if (hot_path && *hot_path && hot_mb > 0) { c.hot_path = hot_path; c.hot_mb = hot_mb; c.moe_dedup = 1; }
        c.kv8 = (flags & 1) != 0;
        c.pool16 = (flags & 2) != 0;
        if (prefill_chunk > 0) c.prefill_chunk = prefill_chunk;
        return new Engine(c);
    } catch (const std::exception& e) {
        fprintf(stderr, "mdl_create4: %s\n", e.what());
        return nullptr;
    }
}
MDL_API void mdl_destroy(void* h) { delete (Engine*)h; }
MDL_API void mdl_spec_thresholds(void* h, float p_draft, float p_verify) {
    ((Engine*)h)->set_spec_thresholds(p_draft, p_verify);
}
// drafting settings while running (between requests): k = most drafts a step (1..3); 0 on success, -1 on error
MDL_API int mdl_spec_set(void* h, int k, float p_draft, float p_verify) {
    try { ((Engine*)h)->set_spec(k, p_draft, p_verify); return 0; }
    catch (const std::exception& e) { fprintf(stderr, "mdl_spec_set: %s\n", e.what()); return -1; }
}
// out[0] passes, out[1] tokens verified, out[2] draft rows computed, out[3] drafts accepted (since the last spec_begin)
MDL_API void mdl_spec_stats(void* h, double* out) { ((Engine*)h)->spec_stats(out); }
MDL_API void mdl_spec_begin(void* h, int next) { ((Engine*)h)->spec_begin(next); }
// feeds the pending token and its drafts; writes the new tokens (1..spec_k+1) to out, returns their count (-1: error)
MDL_API int mdl_spec_step(void* h, int* out) {
    try { return ((Engine*)h)->spec_step(out); } catch (const std::exception& e) { fprintf(stderr, "mdl_spec_step: %s\n", e.what()); return -1; }
}
// sampling for the next prefill / steps (temperature 0: greedy; top_p 1 and top_k 0: off); 0 on success, -1 on error.
// Exact and the same tokens with or without drafting; the same seed, prompt and settings give the same output.
MDL_API int mdl_sample_set(void* h, float temperature, float top_p, int top_k, unsigned long long seed) {
    try { ((Engine*)h)->set_sampling(temperature, top_p, top_k, seed); return 0; }
    catch (const std::exception& e) { fprintf(stderr, "mdl_sample_set: %s\n", e.what()); g_err = e.what(); return -1; }
}
MDL_API double mdl_spec_accept_rate(void* h) { return ((Engine*)h)->spec_accept_rate(); }
MDL_API void mdl_reset(void* h) { ((Engine*)h)->reset(); }
MDL_API int mdl_position(void* h) { return ((Engine*)h)->position(); }
// ---- prefix-cache checkpoints (version 9)
MDL_API int mdl_ckpt_save(void* h) {
    try { return ((Engine*)h)->ckpt_save(); }
    catch (const std::exception& e) { g_err = e.what(); fprintf(stderr, "mdl_ckpt_save: %s\n", e.what()); return -1; }
}
MDL_API int mdl_ckpt_restore(void* h, int id) {
    try { return ((Engine*)h)->ckpt_restore(id); }
    catch (const std::exception& e) { g_err = e.what(); fprintf(stderr, "mdl_ckpt_restore: %s\n", e.what()); return -1; }
}
MDL_API void mdl_ckpt_drop(void* h, int id) { ((Engine*)h)->ckpt_drop(id); }
MDL_API void mdl_ckpt_clear(void* h) { ((Engine*)h)->ckpt_clear(); }
// ---- multi-session KV/state store (version 10)
MDL_API int mdl_sess_save(void* h, int id) {
    try { return ((Engine*)h)->sess_save(id); }
    catch (const std::exception& e) { g_err = e.what(); fprintf(stderr, "mdl_sess_save: %s\n", e.what()); return -1; }
}
MDL_API int mdl_sess_load(void* h, int id) {
    try { return ((Engine*)h)->sess_load(id); }
    catch (const std::exception& e) { g_err = e.what(); fprintf(stderr, "mdl_sess_load: %s\n", e.what()); return -1; }
}
MDL_API void mdl_sess_drop(void* h, int id) { ((Engine*)h)->sess_drop(id); }
MDL_API void mdl_sess_clear(void* h) { ((Engine*)h)->sess_clear(); }
MDL_API long long mdl_sess_bytes(void* h, int id) { return (long long)((Engine*)h)->sess_bytes(id); }
// feeds n tokens, returns the next token (greedy or sampled; -1 on error)
MDL_API int mdl_feed(void* h, const int* tokens, int n) {
    try {
        int nxt = -1;
        for (int i = 0; i < n; ++i) nxt = ((Engine*)h)->step(tokens[i]);
        return nxt;
    } catch (const std::exception& e) {
        fprintf(stderr, "mdl_feed: %s\n", e.what());
        return -1;
    }
}
MDL_API int mdl_prefill(void* h, const int* tokens, int n) {
    try { return ((Engine*)h)->prefill(std::vector<int>(tokens, tokens + n)); }
    catch (const std::exception& e) { fprintf(stderr, "mdl_prefill: %s\n", e.what()); return -1; }
}
MDL_API int mdl_launch(void* h, int token) {
    try { ((Engine*)h)->step_launch(token); return 0; } catch (const std::exception& e) { fprintf(stderr, "mdl_launch: %s\n", e.what()); return -1; }
}
MDL_API int mdl_wait(void* h) {
    try { return ((Engine*)h)->step_wait(nullptr); } catch (const std::exception& e) { fprintf(stderr, "mdl_wait: %s\n", e.what()); return -1; }
}
// ---- images (version 8)
// pixels per side of one image token (32), or 0 when no vision encoder is loaded
MDL_API int mdl_vision_cell(void* h) { return ((Engine*)h)->vision_cell(); }
// rgb: H x W x 3 bytes (sides multiples of mdl_vision_cell); out: (H / 32) * (W / 32) x 2048 floats. 0, or -1 (mdl_last_error)
MDL_API int mdl_encode_image(void* h, const unsigned char* rgb, int H, int W, float* out) {
    try { ((Engine*)h)->encode_image(rgb, H, W, out); return 0; }
    catch (const std::exception& e) { g_err = e.what(); fprintf(stderr, "mdl_encode_image: %s\n", e.what()); return -1; }
}
// a prompt holding images (Engine::prefill_mm): img = n_img triples (first token index, rows, cols); emb = their
// embeddings in order. Returns the next token, or -1 (mdl_last_error)
MDL_API int mdl_prefill_mm(void* h, const int* tokens, int n, const float* emb, const int* img, int n_img) {
    try { return ((Engine*)h)->prefill_mm(tokens, n, emb, img, n_img); }
    catch (const std::exception& e) { g_err = e.what(); fprintf(stderr, "mdl_prefill_mm: %s\n", e.what()); return -1; }
}
// the 248320 logits of the last position fed (after mdl_prefill / mdl_prefill_mm / mdl_feed)
MDL_API int mdl_read_logits(void* h, float* out) {
    try { ((Engine*)h)->read_logits(out); return 0; }
    catch (const std::exception& e) { g_err = e.what(); fprintf(stderr, "mdl_read_logits: %s\n", e.what()); return -1; }
}
// the encoder alone (tests): loads it on CUDA device dev; null on failure (mdl_last_error)
MDL_API void* mdl_vision_create(const char* path, int dev) {
    try { g_err.clear(); return new VisionEncoder(path, std::vector<int>{dev}, 256, true); }
    catch (const std::exception& e) { g_err = e.what(); fprintf(stderr, "mdl_vision_create: %s\n", e.what()); return nullptr; }
}
MDL_API int mdl_vision_encode(void* v, const unsigned char* rgb, int H, int W, float* out) {
    try { ((VisionEncoder*)v)->encode(rgb, H, W, out); return 0; }
    catch (const std::exception& e) { g_err = e.what(); fprintf(stderr, "mdl_vision_encode: %s\n", e.what()); return -1; }
}
MDL_API void mdl_vision_destroy(void* v) { delete (VisionEncoder*)v; }

MDL_API int mdl_step_logits(void* h, int token, float* logits) {
    try {
        return ((Engine*)h)->step(token, logits);
    } catch (const std::exception& e) {
        fprintf(stderr, "mdl_step_logits: %s\n", e.what());
        return -1;
    }
}

// ---- multi-slot continuous batching (version 11)
MDL_API int mdl_max_slots(void* h) { return h ? ((Engine*)h)->max_slots() : 0; }
MDL_API void mdl_slot_reset(void* h, int slot) { if (h) ((Engine*)h)->slot_reset(slot); }
MDL_API int mdl_slot_pos(void* h, int slot) { return h ? ((Engine*)h)->slot_pos(slot) : 0; }
MDL_API int mdl_slot_cur_tok(void* h, int slot) { return h ? ((Engine*)h)->slot_cur_tok(slot) : -1; }
MDL_API int mdl_slot_history(void* h, int slot, int* out, int cap) { return h ? ((Engine*)h)->slot_history(slot, out, cap) : 0; }
MDL_API int mdl_slot_has_spec(void* h, int slot) { return (h && ((Engine*)h)->slot_has_spec(slot)) ? 1 : 0; }
MDL_API int mdl_slot_set_sampling(void* h, int slot, float temperature, float top_p, int top_k, unsigned long long seed) {
    try { ((Engine*)h)->slot_set_sampling(slot, temperature, top_p, top_k, seed); return 0; }
    catch (const std::exception& e) { g_err = e.what(); fprintf(stderr, "mdl_slot_set_sampling: %s\n", e.what()); return -1; }
}
MDL_API int mdl_slot_fork(void* h, int src_slot, int dst_slot, int n_prefix) {
    try { return ((Engine*)h)->slot_fork(src_slot, dst_slot, n_prefix); }
    catch (const std::exception& e) { g_err = e.what(); fprintf(stderr, "mdl_slot_fork: %s\n", e.what()); return -1; }
}
MDL_API int mdl_slot_prefill_chunk(void* h, int slot, const int* toks, int n, int pos0, int compute_logits, int claim_spec) {
    try { return ((Engine*)h)->slot_prefill_chunk(slot, toks, n, pos0, compute_logits != 0, claim_spec != 0); }
    catch (const std::exception& e) { g_err = e.what(); fprintf(stderr, "mdl_slot_prefill_chunk: %s\n", e.what()); return -1; }
}
MDL_API int mdl_slot_prefill(void* h, int slot, const int* toks, int n, int claim_spec) {
    return mdl_slot_prefill_chunk(h, slot, toks, n, 0, 1, claim_spec);
}
MDL_API int mdl_slot_extend(void* h, int slot, const int* toks, int n, int claim_spec) {
    if (!h) return -1;
    return mdl_slot_prefill_chunk(h, slot, toks, n, ((Engine*)h)->slot_pos(slot), 1, claim_spec);
}
MDL_API int mdl_slot_decode_spec(void* h, int slot, int* out_toks, int max_emit) {
    try { return ((Engine*)h)->slot_decode_spec(slot, out_toks, max_emit); }
    catch (const std::exception& e) { g_err = e.what(); fprintf(stderr, "mdl_slot_decode_spec: %s\n", e.what()); return -1; }
}
MDL_API int mdl_decode_batch(void* h, const int* slot_ids, int B, int* out_toks) {
    try { return ((Engine*)h)->decode_batch(slot_ids, B, out_toks); }
    catch (const std::exception& e) { g_err = e.what(); fprintf(stderr, "mdl_decode_batch: %s\n", e.what()); return -1; }
}
}
