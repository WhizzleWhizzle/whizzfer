// DeepSeek-V4.1-Flash (Maya-S IQ2_XXS) multi-shard GGUF + DSpark loader implementation.
#define _CRT_SECURE_NO_WARNINGS
#include "ds41_load.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

namespace ds41 {

uint64_t ggml_type_nbytes(uint32_t t, uint64_t n) {
    switch (t) {
        case 0:  return n * 4;                   // F32
        case 1:  return n * 2;                   // F16
        case 2:  return (n / 32) * 18;           // Q4_0
        case 8:  return (n / 32) * 34;           // Q8_0
        case 10: return (n / 256) * 84;          // Q2_K
        case 11: return (n / 256) * 110;         // Q3_K
        case 12: return (n / 256) * 144;         // Q4_K
        case 13: return (n / 256) * 176;         // Q5_K
        case 14: return (n / 256) * 210;         // Q6_K
        case 16: return (n / 256) * 66;          // IQ2_XXS
        case 17: return (n / 256) * 74;          // IQ2_XS
        case 19: return (n / 256) * 50;          // IQ1_S
        case 20: return (n / 32) * 18;           // IQ4_NL
        case 28: return (n / 256) * 56;          // IQ1_M
        case 30: return n * 2;                   // BF16
        default: return 0;
    }
}

static size_t gguf_scalar_size(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
    }
}

static bool rd_u32(FILE* f, uint32_t& v) { return fread(&v, 4, 1, f) == 1; }
static bool rd_u64(FILE* f, uint64_t& v) { return fread(&v, 8, 1, f) == 1; }
static bool rd_str(FILE* f, std::string& s) {
    uint64_t n = 0;
    if (!rd_u64(f, n)) return false;
    s.resize((size_t)n);
    if (n > 0 && fread(&s[0], 1, (size_t)n, f) != n) return false;
    return true;
}

static double rd_scalar_num(FILE* f, uint32_t t) {
    if (t == 0) { uint8_t v; fread(&v,1,1,f); return (double)v; }
    if (t == 1) { int8_t v; fread(&v,1,1,f); return (double)v; }
    if (t == 2) { uint16_t v; fread(&v,2,1,f); return (double)v; }
    if (t == 3) { int16_t v; fread(&v,2,1,f); return (double)v; }
    if (t == 4) { uint32_t v; fread(&v,4,1,f); return (double)v; }
    if (t == 5) { int32_t v; fread(&v,4,1,f); return (double)v; }
    if (t == 6) { float v; fread(&v,4,1,f); return (double)v; }
    if (t == 7) { uint8_t v; fread(&v,1,1,f); return (double)v; }
    if (t == 10) { uint64_t v; fread(&v,8,1,f); return (double)v; }
    if (t == 11) { int64_t v; fread(&v,8,1,f); return (double)v; }
    if (t == 12) { double v; fread(&v,8,1,f); return v; }
    return 0.0;
}

static uint64_t rd_scalar_u64(FILE* f, uint32_t t) {
    if (t == 4) { uint32_t v; fread(&v,4,1,f); return v; }
    if (t == 5) { int32_t v; fread(&v,4,1,f); return (uint64_t)(int64_t)v; }
    if (t == 10) { uint64_t v; fread(&v,8,1,f); return v; }
    if (t == 11) { int64_t v; fread(&v,8,1,f); return (uint64_t)v; }
    return (uint64_t)rd_scalar_num(f, t);
}

static bool parse_gguf_shard(const std::string& path, int file_idx, ModelConfig& cfg,
                             std::unordered_map<std::string, TensorLoc>& tensors, std::string* err) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { if (err) *err = "Cannot open shard: " + path; return false; }
    char magic[4];
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "GGUF", 4) != 0) {
        fclose(f); if (err) *err = "Invalid GGUF magic: " + path; return false;
    }
    uint32_t ver = 0; uint64_t nt = 0, nk = 0;
    rd_u32(f, ver); rd_u64(f, nt); rd_u64(f, nk);

    uint64_t align = 32;
    std::vector<int> kv_src_list, idx_src_list;

    for (uint64_t i = 0; i < nk; ++i) {
        std::string key;
        if (!rd_str(f, key)) { fclose(f); return false; }
        uint32_t vt = 0; rd_u32(f, vt);
        if (vt == 8) {
            std::string val; rd_str(f, val);
        } else if (vt == 9) {
            uint32_t et = 0; uint64_t n = 0;
            rd_u32(f, et); rd_u64(f, n);
            if (et == 8) {
                for (uint64_t j = 0; j < n; ++j) { std::string s; rd_str(f, s); }
            } else if (file_idx == 0 && key == "deepseek41.attention.compress_ratios") {
                for (uint64_t j = 0; j < n; ++j) {
                    int v = (int)rd_scalar_u64(f, et);
                    if (j < 48) cfg.compress_ratios[j] = v;
                }
            } else if (file_idx == 0 && key == "deepseek41.attention.kv_source_layers") {
                for (uint64_t j = 0; j < n; ++j) kv_src_list.push_back((int)rd_scalar_u64(f, et));
            } else if (file_idx == 0 && key == "deepseek41.attention.indexer.source_layers") {
                for (uint64_t j = 0; j < n; ++j) idx_src_list.push_back((int)rd_scalar_u64(f, et));
            } else if (file_idx == 0 && key == "deepseek41.engram.token_map") {
                cfg.engram_token_map.resize((size_t)n);
                for (uint64_t j = 0; j < n; ++j) cfg.engram_token_map[j] = (int32_t)rd_scalar_u64(f, et);
            } else if (file_idx == 0 && key == "deepseek41.ple.layers") {
                cfg.engram_n_modules = (int)n;
                for (uint64_t j = 0; j < n && j < 4; ++j) cfg.engram_layers[j] = (int)rd_scalar_u64(f, et);
            } else if (file_idx == 0 && key == "deepseek41.ple.layer_multipliers") {
                cfg.engram_multipliers.resize((size_t)n);
                for (uint64_t j = 0; j < n; ++j) cfg.engram_multipliers[j] = rd_scalar_u64(f, et);
            } else if (file_idx == 0 && key == "deepseek41.ple.head_offsets") {
                cfg.engram_head_offsets.resize((size_t)n);
                for (uint64_t j = 0; j < n; ++j) cfg.engram_head_offsets[j] = rd_scalar_u64(f, et);
            } else if (file_idx == 0 && key == "deepseek41.ple.head_vocab_sizes") {
                cfg.engram_head_primes.resize((size_t)n);
                for (uint64_t j = 0; j < n; ++j) cfg.engram_head_primes[j] = rd_scalar_u64(f, et);
            } else if (file_idx == 0 && key == "deepseek41.dspark.target_layers") {
                for (uint64_t j = 0; j < n && j < 3; ++j) cfg.dspark_target_layers[j] = (int)rd_scalar_u64(f, et);
            } else {
                _fseeki64(f, (int64_t)(n * gguf_scalar_size(et)), SEEK_CUR);
            }
        } else {
            double dv = rd_scalar_num(f, vt);
            if (key == "general.alignment") align = (uint64_t)dv;
            if (file_idx == 0) {
                if (key == "deepseek41.block_count") cfg.n_layers = (int)dv;
                else if (key == "deepseek41.embedding_length") cfg.hidden_size = (int)dv;
                else if (key == "deepseek41.expert_feed_forward_length") cfg.moe_inter = (int)dv;
                else if (key == "deepseek41.expert_count") cfg.n_experts = (int)dv;
                else if (key == "deepseek41.expert_used_count") cfg.topk = (int)dv;
                else if (key == "deepseek41.expert_weights_scale") cfg.route_scale = (float)dv;
                else if (key == "deepseek41.attention.layer_norm_rms_epsilon") cfg.rms_eps = (float)dv;
                else if (key == "deepseek41.attention.sliding_window") cfg.sliding_window = (int)dv;
                else if (key == "deepseek41.attention.indexer.top_k") cfg.index_topk = (int)dv;
                else if (key == "deepseek41.attention.indexer.candidate_source_layer") cfg.cand_src = (int)dv;
                else if (key == "deepseek41.attention.indexer.candidate_top_k_blocks") cfg.cand_topk_blocks = (int)dv;
                else if (key == "deepseek41.attention.indexer.candidate_block_size") cfg.cand_block_size = (int)dv;
                else if (key == "deepseek41.engram.pad_token_id") cfg.engram_pad_id = (int)dv;
                else if (key == "deepseek41.ple.ngram_size") cfg.engram_max_ngram = (int)dv;
                else if (key == "deepseek41.ple.heads_per_ngram") cfg.engram_n_heads = (int)dv;
                else if (key == "deepseek41.embedding_length_per_layer_input") cfg.engram_head_dim = (int)dv;
                else if (key == "deepseek41.dspark.block_size") cfg.dspark_block_size = (int)dv;
                else if (key == "deepseek41.dspark.noise_token_id") cfg.dspark_noise_token_id = (int)dv;
                else if (key == "deepseek41.dspark.markov_rank") cfg.dspark_markov_rank = (int)dv;
                else if (key == "deepseek41.dspark.expert_count") cfg.dspark_n_experts = (int)dv;
                else if (key == "deepseek41.dspark.expert_used_count") cfg.dspark_topk = (int)dv;
            }
        }
    }

    if (file_idx == 0 && !kv_src_list.empty()) {
        int last_kv = -1, last_idx = -1;
        for (int il = 0; il < cfg.n_layers; ++il) {
            if (std::find(kv_src_list.begin(), kv_src_list.end(), il) != kv_src_list.end()) last_kv = il;
            if (std::find(idx_src_list.begin(), idx_src_list.end(), il) != idx_src_list.end()) last_idx = il;
            cfg.kv_src[il] = (cfg.compress_ratios[il] == 0) ? -1 : last_kv;
            cfg.topk_src[il] = (cfg.compress_ratios[il] == 0) ? -1 : last_idx;
        }
    }

    std::vector<TensorLoc> local_t;
    local_t.reserve((size_t)nt);
    for (uint64_t i = 0; i < nt; ++i) {
        TensorLoc tl;
        rd_str(f, tl.name);
        uint32_t nd = 0; rd_u32(f, nd);
        tl.n_dims = (int)nd;
        uint64_t ne = 1;
        for (uint32_t d = 0; d < nd; ++d) {
            uint64_t dm = 0; rd_u64(f, dm);
            if (d < 4) tl.dims[d] = dm;
            ne *= dm;
        }
        rd_u32(f, tl.type);
        uint64_t rel_off = 0; rd_u64(f, rel_off);
        tl.file_idx = file_idx;
        tl.file_offset = rel_off;
        tl.nbytes = ggml_type_nbytes(tl.type, ne);
        local_t.push_back(std::move(tl));
    }

    int64_t pos = _ftelli64(f);
    uint64_t data_start = (((uint64_t)pos + align - 1) / align) * align;
    for (auto& tl : local_t) {
        tl.file_offset += data_start;
        tensors[tl.name] = std::move(tl);
    }
    fclose(f);
    return true;
}

// Simple parser for Maya's dspark-xs2.json ("tensors": [[name, dtype, offset, nbytes, [shape...]], ...])
static bool parse_dspark_json(const std::string& json_path, std::unordered_map<std::string, DSparkTensorLoc>& out) {
    std::ifstream ifs(json_path);
    if (!ifs) return false;
    std::stringstream ss; ss << ifs.rdbuf();
    std::string s = ss.str();
    size_t p = s.find("\"tensors\"");
    if (p == std::string::npos) return false;
    p = s.find('[', p);
    if (p == std::string::npos) return false;
    ++p;
    while (p < s.size()) {
        size_t q = s.find('[', p);
        if (q == std::string::npos) break;
        size_t s1 = s.find('"', q + 1); if (s1 == std::string::npos) break;
        size_t s2 = s.find('"', s1 + 1);
        std::string name = s.substr(s1 + 1, s2 - s1 - 1);
        size_t d1 = s.find('"', s2 + 1);
        size_t d2 = s.find('"', d1 + 1);
        std::string dtype = s.substr(d1 + 1, d2 - d1 - 1);
        size_t c1 = s.find(',', d2 + 1);
        size_t c2 = s.find(',', c1 + 1);
        size_t c3 = s.find(',', c2 + 1);
        uint64_t off = std::stoull(s.substr(c1 + 1, c2 - c1 - 1));
        uint64_t nb  = std::stoull(s.substr(c2 + 1, c3 - c2 - 1));
        size_t sh0 = s.find('[', c3 + 1);
        size_t sh1 = s.find(']', sh0 + 1);
        DSparkTensorLoc loc;
        loc.name = name; loc.dtype = dtype; loc.offset = off; loc.nbytes = nb;
        std::stringstream shss(s.substr(sh0 + 1, sh1 - sh0 - 1));
        std::string tok;
        while (std::getline(shss, tok, ',')) {
            if (!tok.empty()) loc.shape.push_back(std::stoull(tok));
        }
        out[name] = std::move(loc);
        size_t end_entry = s.find(']', sh1 + 1);
        if (end_entry == std::string::npos) break;
        p = end_entry + 1;
        while (p < s.size() && (s[p] == ' ' || s[p] == '\n' || s[p] == '\r' || s[p] == ',')) ++p;
        if (p < s.size() && s[p] == ']') break;
    }
    return !out.empty();
}

bool ModelFiles::load(const std::string& main_dir, const std::string& engram_path, std::string* err) {
    shard_paths.clear();
    tensors.clear();
    const std::string stem = "DeepSeek-V4.1-Flash-1214-Maya-S-IQ2_XXS";
    for (int i = 1; i <= 4; ++i) {
        char buf[64];
        snprintf(buf, sizeof(buf), "-%05d-of-00005.gguf", i);
        std::string p = main_dir + "\\" + stem + buf;
        shard_paths.push_back(p);
        if (!parse_gguf_shard(p, i - 1, cfg, tensors, err)) return false;
    }
    if (!engram_path.empty()) {
        int idx = (int)shard_paths.size();
        shard_paths.push_back(engram_path);
        if (!parse_gguf_shard(engram_path, idx, cfg, tensors, err)) return false;
    }
    std::string ds_json = main_dir + "\\dspark-xs2.json";
    std::string ds_bin  = main_dir + "\\dspark-xs2.bin";
    if (parse_dspark_json(ds_json, dspark_tensors)) {
        FILE* f = fopen(ds_bin.c_str(), "rb");
        if (f) { fclose(f); has_dspark = true; dspark_bin_path = ds_bin; }
    }
    return true;
}

const TensorLoc* ModelFiles::find(const std::string& name) const {
    auto it = tensors.find(name);
    return it == tensors.end() ? nullptr : &it->second;
}

bool ModelFiles::read_tensor(const TensorLoc& t, void* dst, uint64_t sub_off, uint64_t sub_len) const {
    uint64_t len = sub_len ? sub_len : t.nbytes;
    FILE* f = fopen(shard_paths[t.file_idx].c_str(), "rb");
    if (!f) return false;
    _fseeki64(f, (int64_t)(t.file_offset + sub_off), SEEK_SET);
    bool ok = (fread(dst, 1, (size_t)len, f) == len);
    fclose(f);
    return ok;
}

bool ModelFiles::read_dspark_tensor(const std::string& name, void* dst, uint64_t sub_off, uint64_t sub_len) const {
    auto it = dspark_tensors.find(name);
    if (it == dspark_tensors.end()) return false;
    uint64_t len = sub_len ? sub_len : it->second.nbytes;
    FILE* f = fopen(dspark_bin_path.c_str(), "rb");
    if (!f) return false;
    _fseeki64(f, (int64_t)(it->second.offset + sub_off), SEEK_SET);
    bool ok = (fread(dst, 1, (size_t)len, f) == len);
    fclose(f);
    return ok;
}

}  // namespace ds41
