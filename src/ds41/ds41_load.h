// DeepSeek-V4.1-Flash (Maya-S IQ2_XXS) multi-shard GGUF + DSpark loader.
#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>

namespace ds41 {

struct ModelConfig {
    int n_layers = 40;
    int hidden_size = 5120;
    int moe_inter = 2304;
    int vocab_size = 129280;
    int n_heads = 64;
    int n_kv_heads = 1;
    int head_dim = 512;
    int rope_dim = 64;
    int q_lora_rank = 1280;
    int o_lora_rank = 1024;
    int o_groups = 8;
    int sliding_window = 128;
    float rms_eps = 1e-20f;
    float rope_theta = 10000.0f;
    float compress_rope_theta = 160000.0f;
    float yarn_factor = 16.0f;
    float yarn_beta_fast = 32.0f;
    float yarn_beta_slow = 1.0f;
    int yarn_orig_ctx = 65536;

    int n_experts = 384;
    int topk = 6;
    float route_scale = 1.5f;
    float swiglu_limit = 10.0f;

    int hc_mult = 4;
    int hc_sinkhorn_iters = 20;
    float hc_eps = 1e-6f;

    int index_n_heads = 32;
    int index_head_dim = 128;
    int index_topk = 512;
    int cand_src = 20;
    int cand_topk_blocks = 2048;
    int cand_block_size = 8;

    int compress_ratios[48] = {};
    int kv_src[48] = {};
    int topk_src[48] = {};

    // Engram
    int engram_layers[4] = {-1, -1, -1, -1};
    int engram_n_modules = 0;
    int engram_max_ngram = 4;
    int engram_n_heads = 8;      // per ngram order -> 24 cols per module
    int engram_head_dim = 256;
    int engram_pad_id = 2;
    std::vector<int32_t> engram_token_map;
    std::vector<uint64_t> engram_multipliers;   // n_modules * max_ngram
    std::vector<uint64_t> engram_head_offsets;  // global row offsets into per_layer_token_embd
    std::vector<uint64_t> engram_head_primes;   // bucket sizes

    // DSpark
    int dspark_n_layers = 3;
    int dspark_block_size = 5;
    int dspark_noise_token_id = 128799;
    int dspark_markov_rank = 256;
    int dspark_n_experts = 128;
    int dspark_topk = 3;
    int dspark_target_layers[3] = {37, 38, 39};
};

struct TensorLoc {
    std::string name;
    int file_idx = -1;       // index into ModelFiles::shard_paths
    uint64_t file_offset = 0; // absolute byte offset inside shard file
    uint64_t nbytes = 0;
    uint32_t type = 0;       // GGML type id
    int n_dims = 0;
    uint64_t dims[4] = {};
};

struct DSparkTensorLoc {
    std::string name;
    std::string dtype;
    uint64_t offset = 0;
    uint64_t nbytes = 0;
    std::vector<uint64_t> shape;
};

struct ModelFiles {
    ModelConfig cfg;
    std::vector<std::string> shard_paths;   // 0..3 main shards on D:, 4 engram shard on F:
    std::unordered_map<std::string, TensorLoc> tensors;

    // Optional DSpark sidecar (dspark-xs2.bin + dspark-xs2.json)
    bool has_dspark = false;
    std::string dspark_bin_path;
    std::unordered_map<std::string, DSparkTensorLoc> dspark_tensors;

    bool load(const std::string& main_dir, const std::string& engram_path, std::string* err);
    const TensorLoc* find(const std::string& name) const;
    bool read_tensor(const TensorLoc& t, void* dst, uint64_t sub_off = 0, uint64_t sub_len = 0) const;
    bool read_dspark_tensor(const std::string& name, void* dst, uint64_t sub_off = 0, uint64_t sub_len = 0) const;
};

uint64_t ggml_type_nbytes(uint32_t type, uint64_t nelems);

}  // namespace ds41
