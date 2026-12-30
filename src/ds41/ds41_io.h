// Dual-NVMe IOCP Async Direct-I/O Streamer + Engram Reader + 3-Tier Dynamic Expert Cache.
#pragma once
#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include "ds41_load.h"

namespace ds41 {

static constexpr size_t EXP_MAT_BYTES = 3041280ULL;  // 2304 * 20 * 66 = 5120 * 9 * 66
static constexpr size_t EXP_BYTES     = 3 * EXP_MAT_BYTES; // 9,123,840 B
static constexpr size_t EXP_ALIGNED   = ((EXP_BYTES + 4095ULL) & ~4095ULL); // 9,125,888 B (4KB aligned)
static constexpr size_t P3_MAT_BYTES  = 4700160ULL;  // 2304 * 20 * 102 = 5120 * 9 * 102 (100% bit-exact PLANAR3!)
static constexpr size_t P3_EXP_BYTES  = 3 * P3_MAT_BYTES; // 14,100,480 B (78.3 GB/s DDR5-6400 CPU!)

struct ExpertDiskLoc {
    // Default GGUF location (3 separate matrices in shard_idx on D:)
    int shard_idx = -1;
    uint64_t gate_off = 0;
    uint64_t up_off = 0;
    uint64_t down_off = 0;
    // Optional packed contiguous 4KB-aligned stripe mirror (e.g. on F: 970 EVO Plus for dual-NVMe 10 GB/s!)
    bool in_stripe_f = false;
    uint64_t stripe_f_off = 0;
};

struct ExpertPtrs {
    const uint8_t* gate = nullptr;
    const uint8_t* up = nullptr;
    const uint8_t* down = nullptr;
    int8_t tier = -1; // 0 = GPU0 VRAM, 1 = GPU1 VRAM, 2 = RAM cache (pinned/resident), 3 = SSD staging
    int32_t slot = -1;
    bool is_p3 = false; // true = PLANAR3 bit-exact repacked layout in RAM!
};

struct VramSwap {
    int ram_key = -1;
    int ram_slot = -1;
    uint8_t* ram_ptr = nullptr;
    int vram_gpu = -1;
    int vram_slot = -1;
    int vram_key = -1;
    uint8_t* vram_ptr = nullptr;
};

// Async IOCP Dual-NVMe reader + RAM Arena Cache (2-hit admission Clock/SLRU) + Online VRAM LFU Manager
class ExpertStore {
public:
    ExpertStore();
    ~ExpertStore();

    // Initialize from loaded ModelFiles + optional stripe_f_path on F:
    // ram_gb_target: how many GB of host DDR5 RAM to reserve for Tier-2 expert cache (e.g. 46..50 GB)
    // n_staging: number of 9.13 MB pinned staging slots for concurrent NVMe reads (e.g. 64..96)
    // ram_mode: 0 = compact IQ2_XXS (up to 22 GB pinned), 1 = all PLANAR3 (CPU 78 GB/s),
    //           2 = Hybrid (up to 22 GB DMA-pinned IQ2 for Gen-5 GPU 0 + remaining unpinned PLANAR3 for 78 GB/s CPU!)
    bool init(const ModelFiles& mf, const std::string& stripe_f_path,
              double ram_gb_target, int n_staging, std::string* err, int ram_mode = 0);
    bool is_p3_ram() const;
    bool is_ram_p3(int ram_slot) const;
    bool read_iq2_sync(int key, uint8_t* dst_exp_bytes);
    void pack_iq2_to_ram_slot(const uint8_t* iq2_exp_bytes, uint8_t* ram_slot_ptr, int ram_slot);
    void shutdown();

    // Register VRAM-resident experts (so store knows not to allocate RAM/SSD for them)
    void set_vram_resident(int layer, int exp, int8_t gpu_id, int32_t vram_slot,
                           const uint8_t* d_gate, const uint8_t* d_up, const uint8_t* d_down);

    // Online dynamic VRAM promotion: decay LFU counts periodically & find profitable RAM<->VRAM swaps
    void decay_lfu();
    void find_vram_swaps(int max_swaps, int min_margin, std::vector<VramSwap>& out) const;
    void commit_vram_swap(const VramSwap& sw);
    // Online dynamic Unpinned -> Pinned RAM promotion (keeps top 22.4 GB hot RAM 100% zero-copy DMA-pinned!)
    int promote_unpinned_to_pinned(int max_swaps, int min_margin, uint8_t* tmp_exp_buf);
    // Optional multi-threaded fast memcpy hook (e.g. CpuExpertPool::parallel_memcpy @ 65 GB/s!)
    using FastMemcpyFn = void (*)(void* dst, const void* src, size_t nbytes, void* ctx);
    void set_fast_memcpy(FastMemcpyFn fn, void* ctx);
    // Double-buffered async staging support for prefill (bank 0 or 1!)
    void set_staging_bank(int bank);
    void submit_read_bank(int bank, int layer, int exp);
    bool is_staged_bank(int bank, int layer, int exp) const;
    void wait_bank(int bank);
    ExpertPtrs get_staged_bank(int bank, int layer, int exp) const;
    void release_bank(int bank, bool allow_promote = true);
    void clear_bank(int bank);
    // Direct insert into RAM arena (e.g. during prefill hot seeding)
    bool insert_ram(int layer, int exp, const uint8_t* gate, const uint8_t* up, const uint8_t* down, uint32_t init_lfu = 4);
    // Boost LFU score directly (e.g. from prefill token routing counts)
    void add_lfu(int layer, int exp, uint32_t delta);
    // Check if a Tier-2 RAM slot or staging buffer is CUDA-pinned (zero-copy hardware DMA capable!)
    bool is_ram_pinned(int ram_slot) const;
    bool is_stage_pinned() const;

    // Pop next completed SSD expert from IOCP immediately (streaming overlap with remaining NVMe reads!)
    // Returns expert key (>= 0) and fills *out_ptrs, or -1 when no pending ops remain.
    int wait_next_staged(int bank, bool banked, ExpertPtrs* out_ptrs);

    // Preload hottest experts into RAM cache at startup (given ranked list of (layer, exp) pairs)
    int preload_ram(const std::vector<std::pair<int,int>>& ranked_experts, int max_count = -1);

    // Lookup an expert across Tier 0/1/2 (returns tier >= 0 if resident, -1 if SSD miss)
    ExpertPtrs lookup(int layer, int exp) const;
    bool is_resident(int layer, int exp) const;
    int8_t peek_tier(int layer, int exp) const;

    // Submit async Dual-NVMe read for a missing expert into a staging slot (returns handle >= 0, or -1 if already in flight)
    // If promote_on_complete is true and expert has seen >=2 hits, it will be copied into the RAM arena on wait().
    int submit_read(int layer, int exp);

    // Wait for all in-flight reads for a given layer (or all in-flight if layer < 0), returning pointers for (layer, exp)
    void wait_all();
    ExpertPtrs get_staged(int layer, int exp) const;
    void release_staging(); // call after layer finishes computing staged experts (promotes 2-hit experts to RAM arena)

    // Async Engram Q6_K row reader (submits all row reads for NT tokens x 24 heads x 2 modules before Layer 0!)
    void engram_submit(const int32_t* row_ids, int n_rows);
    // Wait and dequantize the gathered Q6_K rows into float out[n_rows * 256]
    void engram_wait_dequant(float* out_f32);

    // Layer-major streaming helper: read a contiguous range [e0, e0+count) of experts of layer `il`
    // directly into caller-provided aligned buffer `dst` (size >= count * EXP_ALIGNED) using Dual-NVMe IOCP!
    double read_layer_range(int layer, int e0, int count, uint8_t* dst);

    // Build optional contiguous stripe mirror on F: (e.g. ~28 GB for 1/3 of cold experts)
    static bool build_stripe_f(const ModelFiles& mf, const std::string& stripe_f_path,
                               const std::vector<std::pair<int,int>>& cold_experts_for_f, std::string* err);

    struct Stats {
        uint64_t lookups = 0;
        uint64_t hits_gpu0 = 0;
        uint64_t hits_gpu1 = 0;
        uint64_t hits_ram = 0;
        uint64_t misses_ssd = 0;
        uint64_t ssd_bytes_read = 0;
        uint64_t ram_promotions = 0;
        double ssd_wait_ms = 0.0;
    };
    Stats stats() const;
    void reset_stats();
    int ram_capacity() const;

private:
    struct Impl;
    Impl* p = nullptr;
};

}  // namespace ds41
