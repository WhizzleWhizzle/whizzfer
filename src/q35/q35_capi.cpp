// Cross-platform C API DLL / Shared Library for Whizzfer q35 (q35.dll / libq35.so)
// Compatible with server/batch_scheduler.py (ContinuousBatchScheduler) & server/serve_q35.py!
// Supports BOTH Option A (GGUF) and Option B (EXL3) + up to 2 simultaneous live LoRAs!
#include "q35_engine.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

static std::string g_err;

struct Q35Handle {
    q35::Engine eng;
    q35::Options opt;
    q35::SamplingParams default_sp{};
    int eos_ids[4] = {248046, 248044, -1, -1};
    int n_eos = 2;
};

static inline bool is_eos(const Q35Handle* h, int tok) {
    for (int i = 0; i < h->n_eos; ++i) if (tok == h->eos_ids[i]) return true;
    return false;
}

#ifdef _WIN32
#define Q35_API __declspec(dllexport)
#else
#define Q35_API __attribute__((visibility("default")))
#endif

extern "C" {

Q35_API int q35_version() { return 1; }
Q35_API const char* q35_last_error() { return g_err.c_str(); }

// Keys: model, lora0/lora, lora0_scale/lora_scale, lora1, lora1_scale, ctx, max_slots, gpu,
//       kv_q8, pf_chunk, gdn_interleaved, temperature, top_p, top_k, seed, eos_ids, verbose.
Q35_API void* q35_create(const char* kv_text) {
    try {
        auto* h = new Q35Handle();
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
            if (k == "model") h->opt.model_path = v;
            else if (k == "lora" || k == "lora0") h->opt.lora_paths[0] = v;
            else if (k == "lora_scale" || k == "lora0_scale") h->opt.lora_scales[0] = F();
            else if (k == "lora1") h->opt.lora_paths[1] = v;
            else if (k == "lora1_scale") h->opt.lora_scales[1] = F();
            else if (k == "ctx") h->opt.max_ctx = I();
            else if (k == "max_slots") h->opt.max_slots = I();
            else if (k == "gpu") h->opt.gpu = I();
            else if (k == "kv_q8") h->opt.kv_q8 = B();
            else if (k == "pf_chunk") h->opt.pf_chunk = I();
            else if (k == "gdn_interleaved") h->opt.gdn_interleaved = I();
            else if (k == "temperature") h->default_sp.temperature = F();
            else if (k == "top_p") h->default_sp.top_p = F();
            else if (k == "top_k") h->default_sp.top_k = I();
            else if (k == "seed") h->default_sp.seed = (uint32_t)std::stoul(v);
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
        if (h->opt.model_path.empty()) {
            g_err = "q35_create: model path not set";
            delete h;
            return nullptr;
        }
        std::string err;
        if (!h->eng.load(h->opt, &err)) {
            g_err = err;
            delete h;
            return nullptr;
        }
        for (int s = 0; s < h->eng.max_slots(); ++s) {
            q35::SamplingParams sp = h->default_sp;
            sp.seed += (uint32_t)s * 2654435761u;
            h->eng.set_slot_sampling(s, sp);
        }
        g_err.clear();
        return h;
    } catch (const std::exception& e) {
        g_err = e.what();
        return nullptr;
    }
}

Q35_API void q35_destroy(void* ptr) {
    if (!ptr) return;
    auto* h = (Q35Handle*)ptr;
    h->eng.unload();
    delete h;
}

Q35_API int q35_backend(void* ptr) { return ptr ? (int)((Q35Handle*)ptr)->eng.info().backend : -1; }
Q35_API int q35_max_ctx(void* ptr) { return ptr ? ((Q35Handle*)ptr)->eng.max_ctx() : 0; }
Q35_API int q35_max_slots(void* ptr) { return ptr ? ((Q35Handle*)ptr)->eng.max_slots() : 0; }
Q35_API int q35_num_loras(void* ptr) { return ptr ? ((Q35Handle*)ptr)->eng.num_loras() : 0; }

Q35_API int q35_load_lora(void* ptr, int idx, const char* path, float scale) {
    if (!ptr) return -1;
    std::string err;
    if (!((Q35Handle*)ptr)->eng.load_lora(idx, path ? path : "", scale, &err)) {
        g_err = err;
        return -1;
    }
    return 0;
}

Q35_API void q35_set_lora_scale(void* ptr, int idx, float scale) {
    if (ptr) ((Q35Handle*)ptr)->eng.set_lora_scale(idx, scale);
}

Q35_API float q35_get_lora_scale(void* ptr, int idx) {
    return ptr ? ((Q35Handle*)ptr)->eng.get_lora_scale(idx) : 0.0f;
}

Q35_API void q35_reset(void* ptr) { if (ptr) ((Q35Handle*)ptr)->eng.reset(); }
Q35_API void q35_slot_reset(void* ptr, int slot) { if (ptr) ((Q35Handle*)ptr)->eng.reset_slot(slot); }
Q35_API int  q35_slot_pos(void* ptr, int slot) { return ptr ? ((Q35Handle*)ptr)->eng.slot_pos(slot) : 0; }
Q35_API int  q35_slot_cur_tok(void* ptr, int slot) { return ptr ? ((Q35Handle*)ptr)->eng.slot_cur_tok(slot) : -1; }

Q35_API int q35_slot_history(void* ptr, int slot, int* out, int cap) {
    return ptr ? ((Q35Handle*)ptr)->eng.slot_history(slot, out, cap) : 0;
}

Q35_API void q35_slot_set_sampling(void* ptr, int slot, float temperature, float top_p, int top_k, uint32_t seed) {
    if (!ptr) return;
    q35::SamplingParams sp{temperature, top_p, top_k, seed};
    ((Q35Handle*)ptr)->eng.set_slot_sampling(slot, sp);
}

Q35_API int q35_slot_fork(void* ptr, int src_slot, int dst_slot, int n_prefix) {
    return ptr ? ((Q35Handle*)ptr)->eng.fork_slot(src_slot, dst_slot, n_prefix) : -1;
}

Q35_API int q35_slot_prefill_chunk(void* ptr, int slot, const int* toks, int n, int pos0, int compute_logits) {
    if (!ptr) return -1;
    return ((Q35Handle*)ptr)->eng.prefill_slot_chunk(slot, toks, n, pos0, compute_logits != 0);
}

Q35_API int q35_decode_batch(void* ptr, const int* slots, int B, int* out_toks, int* out_eos) {
    if (!ptr || !slots || !out_toks || B <= 0) return -1;
    auto* h = (Q35Handle*)ptr;
    if (!h->eng.decode_batch(slots, B, out_toks)) {
        g_err = "q35_decode_batch failed";
        return -1;
    }
    if (out_eos) {
        for (int i = 0; i < B; ++i) out_eos[i] = is_eos(h, out_toks[i]) ? 1 : 0;
    }
    return B;
}

} // extern "C"
