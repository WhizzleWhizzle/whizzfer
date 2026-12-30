// Dual-NVMe IOCP Async Direct-I/O Streamer + Engram Q6_K Reader + 3-Tier Dynamic Expert Cache.
#define _CRT_SECURE_NO_WARNINGS
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <cuda_runtime.h>
#include "ds41_io.h"
#include "ds41_iq2.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>
#include <unordered_map>

namespace ds41 {

static constexpr int MAX_LAYERS = 40;
static constexpr int MAX_EXPS   = 384;
static constexpr int TOTAL_EXPS = MAX_LAYERS * MAX_EXPS; // 15,360
static constexpr size_t Q6K_ROW_BYTES = 210; // 256 weights in Q6_K

// Exact Q6_K dequantization for one 256-element Engram row (210 bytes) -> 256 floats
static inline float fp16_to_f32_io(uint16_t h) {
    uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s;
        else { e = 1; while ((m & 0x400u) == 0) { m <<= 1; e--; } m &= 0x3FFu; u = s | ((e + 112u) << 23) | (m << 13); }
    } else if (e == 31) u = s | 0x7F800000u | (m << 13);
    else u = s | ((e + 112u) << 23) | (m << 13);
    float f; memcpy(&f, &u, 4); return f;
}

static void dequant_q6k_row_256(const uint8_t* src, float* dst) {
    const uint8_t* ql = src;
    const uint8_t* qh = src + 128;
    const int8_t*  sc = (const int8_t*)(src + 192);
    uint16_t dh; memcpy(&dh, src + 208, 2);
    const float d = fp16_to_f32_io(dh);

    for (int n = 0; n < 2; ++n) {
        const uint8_t* qlp = ql + n * 64;
        const uint8_t* qhp = qh + n * 32;
        const int8_t*  scp = sc + n * 8;
        float* yp = dst + n * 128;
        for (int l = 0; l < 32; ++l) {
            int is = l / 16;
            int8_t q1 = (int8_t)((qlp[l +  0] & 0xF) | (((qhp[l] >> 0) & 3) << 4)) - 32;
            int8_t q2 = (int8_t)((qlp[l + 32] & 0xF) | (((qhp[l] >> 2) & 3) << 4)) - 32;
            int8_t q3 = (int8_t)((qlp[l +  0] >>  4) | (((qhp[l] >> 4) & 3) << 4)) - 32;
            int8_t q4 = (int8_t)((qlp[l + 32] >>  4) | (((qhp[l] >> 6) & 3) << 4)) - 32;
            yp[l +  0] = d * scp[is + 0] * q1;
            yp[l + 32] = d * scp[is + 2] * q2;
            yp[l + 64] = d * scp[is + 4] * q3;
            yp[l + 96] = d * scp[is + 6] * q4;
        }
    }
}

struct IoReq {
    OVERLAPPED ov;
    int stage_slot;
    int part; // 0=gate, 1=up, 2=down, 3=whole-packed
};

struct StageSlot {
    int key = -1; // layer * 384 + exp
    uint8_t* buf = nullptr; // 3 * (EXP_MAT_BYTES + 8192) aligned for 3 unaligned GGUF reads OR 1 packed read
    const uint8_t* gate = nullptr;
    const uint8_t* up = nullptr;
    const uint8_t* down = nullptr;
    int pending_ops = 0;
};

struct ExpertStore::Impl {
    std::vector<HANDLE> h_shards; // FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED handles for shards 0..3
    HANDLE h_stripe_f = INVALID_HANDLE_VALUE;
    HANDLE h_engram   = INVALID_HANDLE_VALUE;
    HANDLE iocp_exp   = nullptr;
    HANDLE iocp_eng   = nullptr;
    uint64_t engram_base_off = 0;

    ExpertDiskLoc disk[TOTAL_EXPS];
    ExpertPtrs    resident[TOTAL_EXPS]; // Tier 0, 1, or 2
    uint32_t      hit_count[TOTAL_EXPS] = {}; // for 2-hit admission
    uint32_t      lfu_score[TOTAL_EXPS] = {}; // decaying LFU for dynamic VRAM promotion!
    uint8_t       clock_ref[TOTAL_EXPS] = {};

    // VRAM slot tracking for online dynamic RAM <-> VRAM swaps
    std::vector<int>      vram_owner[2];
    std::vector<uint8_t*> vram_base[2];

    // Two independent IOCP banks for double-buffered prefill (bank 0 = decode/default, bank 1 = prefill prefetch)
    HANDLE iocp_bank[2] = {nullptr, nullptr};
    std::vector<HANDLE> h_shards_b1;
    HANDLE h_stripe_f_b1 = INVALID_HANDLE_VALUE;
    int bank_active[2] = {0, 0};
    int bank_io_cur[2] = {0, 0};
    int bank_pending[2] = {0, 0};
    std::unordered_map<int, int> bank_map[2];
    int bank_half = 24;
    int rel_tick = 0;

    // Tier-2 RAM arena: ram_mode 0=IQ2, 1=PLANAR3, 2=Hybrid (pinned IQ2 for Gen-5 GPU0 + unpinned PLANAR3 for 78 GB/s CPU!)
    int                   ram_mode = 0;
    bool                  use_p3_ram = false;
    std::vector<uint8_t*> ram_chunks;
    std::vector<size_t>   ram_chunk_bytes;
    std::vector<bool>     ram_chunk_pinned;
    std::vector<uint8_t*> ram_slots;      // ptr per RAM slot (EXP_BYTES if iq2, P3_EXP_BYTES if p3)
    std::vector<uint8_t>  ram_slot_pin;   // 1 if pinned via cudaHostRegisterPortable
    std::vector<uint8_t>  ram_slot_p3;    // 1 if PLANAR3, 0 if IQ2_XXS
    std::vector<int>      ram_slot_owner; // expert key owning this slot (-1 = free)
    int                   n_pin_slots = 0;
    int                   clock_hand = 0;
    int                   unpin_clock_hand = 0;

    // Staging pool (pinned page-aligned memory for async NVMe Direct-I/O + true async GPU DMA!)
    static constexpr size_t MAT_IO_STRIDE = ((EXP_MAT_BYTES + 8192ULL) + 4095ULL) & ~4095ULL; // 3,051,520 B
    static constexpr size_t STAGE_SLOT_BYTES = 3 * MAT_IO_STRIDE; // 9,154,560 B
    uint8_t* stage_mem = nullptr;
    bool     stage_pinned = false;
    std::vector<StageSlot> stages;
    std::vector<IoReq> io_reqs; // up to 3 * n_staging
    int io_req_cursor = 0;
    int active_stages = 0;
    int total_pending_ops = 0;
    std::unordered_map<int, int> staged_map; // key -> stage slot

    // Engram async gather buffers (up to 6 tokens * 48 rows = 288 rows) + 131K-entry (28.3 MB) Q6_K RAM row cache!
    static constexpr int MAX_ENG_ROWS = 512;
    static constexpr int ENG_CACHE_SIZE = 131072; // power of 2: 131,072 x 216 B = 28.3 MB -> cuts Engram NVMe IOPS 50-75%!
    struct EngCacheSlot {
        int32_t row_id = -1;
        uint8_t q6k[Q6K_ROW_BYTES];
    };
    uint8_t* eng_buf = nullptr; // MAX_ENG_ROWS * 8192 (4KB-aligned read covering 210B row even crossing 4KB boundary)
    std::vector<OVERLAPPED> eng_ovs;
    std::vector<int> eng_skips;
    std::vector<int32_t> eng_io_rowids; // row_id for each submitted NVMe op [0..eng_n_pending)
    std::vector<int32_t> eng_hit_slot;  // cache slot if RAM hit (>=0), else -1
    std::vector<int32_t> eng_io_idx;    // NVMe op index if miss (>=0), else -1
    std::vector<EngCacheSlot> eng_cache;
    int eng_n_rows = 0;
    int eng_n_pending = 0;

    mutable Stats st;
    FastMemcpyFn fast_memcpy = nullptr;
    void*        fast_memcpy_ctx = nullptr;

    static inline uint32_t eng_cache_idx(int32_t row_id) {
        return ((uint32_t)row_id * 2654435761u) & (uint32_t)(ENG_CACHE_SIZE - 1);
    }

    inline void fast_copy(void* dst, const void* src, size_t nbytes) const {
        if (fast_memcpy && nbytes >= 262144ULL) fast_memcpy(dst, src, nbytes, fast_memcpy_ctx);
        else memcpy(dst, src, nbytes);
    }
};

ExpertStore::ExpertStore() : p(new Impl()) {}
ExpertStore::~ExpertStore() { shutdown(); delete p; }

bool ExpertStore::init(const ModelFiles& mf, const std::string& stripe_f_path,
                       double ram_gb_target, int n_staging, std::string* err, int ram_mode) {
    shutdown();
    p->ram_mode = ram_mode;
    p->use_p3_ram = (ram_mode == 1);
    init_iq2_tables();
    p->iocp_exp = CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0, 0);
    p->iocp_bank[0] = p->iocp_exp;
    p->iocp_bank[1] = CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0, 0);
    p->iocp_eng = CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0, 0);

    // Open main shards 0..3 with Direct I/O + Overlapped (2 handles per shard -> 2 independent IOCP banks!)
    for (int i = 0; i < 4 && i < (int)mf.shard_paths.size(); ++i) {
        HANDLE h = CreateFileA(mf.shard_paths[i].c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                               nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            if (err) *err = "CreateFileA failed on shard " + mf.shard_paths[i];
            return false;
        }
        CreateIoCompletionPort(h, p->iocp_bank[0], (ULONG_PTR)(i + 1), 0);
        p->h_shards.push_back(h);

        HANDLE h1 = CreateFileA(mf.shard_paths[i].c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
        CreateIoCompletionPort(h1, p->iocp_bank[1], (ULONG_PTR)(i + 1), 0);
        p->h_shards_b1.push_back(h1);
    }

    // Open Engram shard (index 4) if present
    if (auto* et = mf.find("per_layer_token_embd.weight")) {
        p->engram_base_off = et->file_offset;
        HANDLE h = CreateFileA(mf.shard_paths[et->file_idx].c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                               nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
        if (h != INVALID_HANDLE_VALUE) {
            CreateIoCompletionPort(h, p->iocp_eng, 100, 0);
            p->h_engram = h;
        }
    }

    // Map every (layer, expert) -> file_idx + byte offsets of gate, up, down
    for (int il = 0; il < mf.cfg.n_layers; ++il) {
        char ng[64], nu[64], nd[64];
        snprintf(ng, sizeof(ng), "blk.%d.ffn_gate_exps.weight", il);
        snprintf(nu, sizeof(nu), "blk.%d.ffn_up_exps.weight", il);
        snprintf(nd, sizeof(nd), "blk.%d.ffn_down_exps.weight", il);
        const TensorLoc* tg = mf.find(ng);
        const TensorLoc* tu = mf.find(nu);
        const TensorLoc* td = mf.find(nd);
        if (!tg || !tu || !td) {
            if (err) *err = std::string("Missing expert tensor for layer ") + std::to_string(il);
            return false;
        }
        for (int e = 0; e < mf.cfg.n_experts; ++e) {
            int key = il * MAX_EXPS + e;
            auto& dl = p->disk[key];
            dl.shard_idx = tg->file_idx; // note: gate/up/down might span shard boundary? Handle per-tensor!
            // Verify: in Maya-S shard 4 starts with blk.38.ffn_down_exps! So gate/up of blk.38 are in shard 3 and down is in shard 4!
            // Store per-matrix shard? Let's encode shard in high bits or only if same; WAIT: GOOD CATCH!!
            // Let's handle shard boundary cleanly by packing (shard_idx << 56) | offset!
            dl.gate_off = ((uint64_t)tg->file_idx << 56) | (tg->file_offset + (uint64_t)e * EXP_MAT_BYTES);
            dl.up_off   = ((uint64_t)tu->file_idx << 56) | (tu->file_offset + (uint64_t)e * EXP_MAT_BYTES);
            dl.down_off = ((uint64_t)td->file_idx << 56) | (td->file_offset + (uint64_t)e * EXP_MAT_BYTES);
        }
    }

    // Optional contiguous stripe mirror on F: (header: magic "DS41STRP", uint32 count, pairs[count]{uint32 key, uint64 off})
    if (!stripe_f_path.empty()) {
        FILE* sf = fopen(stripe_f_path.c_str(), "rb");
        if (sf) {
            char mag[8]; uint32_t cnt = 0;
            if (fread(mag, 1, 8, sf) == 8 && memcmp(mag, "DS41STRP", 8) == 0 && fread(&cnt, 4, 1, sf) == 1) {
                for (uint32_t i = 0; i < cnt; ++i) {
                    uint32_t key = 0; uint64_t off = 0;
                    fread(&key, 4, 1, sf); fread(&off, 8, 1, sf);
                    if (key < TOTAL_EXPS) {
                        p->disk[key].in_stripe_f = true;
                        p->disk[key].stripe_f_off = off;
                    }
                }
                HANDLE hf = CreateFileA(stripe_f_path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                        nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
                if (hf != INVALID_HANDLE_VALUE) {
                    CreateIoCompletionPort(hf, p->iocp_bank[0], 99, 0);
                    p->h_stripe_f = hf;
                }
                HANDLE hf1 = CreateFileA(stripe_f_path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                         nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
                if (hf1 != INVALID_HANDLE_VALUE) {
                    CreateIoCompletionPort(hf1, p->iocp_bank[1], 99, 0);
                    p->h_stripe_f_b1 = hf1;
                }
            }
            fclose(sf);
        }
    }

    // Allocate staging pool (page-aligned + cudaHostRegisterPortable for Direct I/O + true async GPU 0/1 DMA!)
    size_t stage_bytes = (size_t)n_staging * Impl::STAGE_SLOT_BYTES;
    p->stage_mem = (uint8_t*)VirtualAlloc(nullptr, stage_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!p->stage_mem) { if (err) *err = "VirtualAlloc stage_mem failed"; return false; }
    for (size_t off = 0; off < stage_bytes; off += 4096) p->stage_mem[off] = 0;
    p->stage_pinned = (cudaHostRegister(p->stage_mem, stage_bytes, cudaHostRegisterPortable) == cudaSuccess);
    if (!p->stage_pinned) cudaGetLastError();
    p->stages.resize(n_staging);
    for (int i = 0; i < n_staging; ++i) p->stages[i].buf = p->stage_mem + (size_t)i * Impl::STAGE_SLOT_BYTES;
    p->io_reqs.resize(n_staging * 3 + 32);
    p->bank_half = n_staging / 2;

    // Allocate Engram gather buffer + 28.3 MB direct-mapped Q6_K row cache (0-lock O(1) hit!)
    p->eng_buf = (uint8_t*)VirtualAlloc(nullptr, (size_t)Impl::MAX_ENG_ROWS * 8192ULL, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    p->eng_ovs.resize(Impl::MAX_ENG_ROWS);
    p->eng_skips.resize(Impl::MAX_ENG_ROWS);
    p->eng_io_rowids.resize(Impl::MAX_ENG_ROWS);
    p->eng_hit_slot.resize(Impl::MAX_ENG_ROWS);
    p->eng_io_idx.resize(Impl::MAX_ENG_ROWS);
    if (p->h_engram != INVALID_HANDLE_VALUE) {
        p->eng_cache.assign(Impl::ENG_CACHE_SIZE, Impl::EngCacheSlot{});
    }

    // Allocate Tier-2 DDR5 RAM arena in ~1 GB chunks (supports pure IQ2, pure PLANAR3, or Hybrid Pinned-IQ2 + Unpinned-PLANAR3!)
    double alloc_gb = 0.0;
    double pinned_gb = 0.0;
    int n_iq2_slots = 0, n_p3_slots = 0;
    bool pin_failed = false;
    const double max_pin_gb = (ram_mode == 1) ? 0.0 : 22.0; // leaves ~3.6 GB WDDM commit headroom!
    while (alloc_gb < ram_gb_target - 0.015) {
        bool want_pin = (!pin_failed && max_pin_gb > 0.0 && pinned_gb + 0.015 < max_pin_gb);
        bool chunk_p3 = (ram_mode == 1) || (ram_mode == 2 && !want_pin);
        size_t sbytes = chunk_p3 ? P3_EXP_BYTES : EXP_BYTES;
        double rem_gb = ram_gb_target - alloc_gb;
        if (want_pin && ram_mode == 2) rem_gb = std::min(rem_gb, max_pin_gb - pinned_gb);
        int max_n = (int)((rem_gb * 1e9) / (double)sbytes);
        if (max_n <= 0) {
            if (want_pin && ram_mode == 2) { pin_failed = true; continue; }
            break;
        }
        int slots_per_chunk = std::max(1, (int)((1024ULL * 1024 * 1024) / sbytes));
        int n = std::min(slots_per_chunk, max_n);
        size_t cb = (size_t)n * sbytes;
        uint8_t* ptr = (uint8_t*)VirtualAlloc(nullptr, cb, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (!ptr) break;
        for (size_t off = 0; off < cb; off += 4096) ptr[off] = 0;
        bool pinned = false;
        if (want_pin && !chunk_p3) {
            if (cudaHostRegister(ptr, cb, cudaHostRegisterPortable) == cudaSuccess) {
                pinned = true;
                pinned_gb += (double)cb / 1e9;
            } else {
                cudaGetLastError();
                pin_failed = true;
            }
        }
        p->ram_chunks.push_back(ptr);
        p->ram_chunk_bytes.push_back(cb);
        p->ram_chunk_pinned.push_back(pinned);
        for (int i = 0; i < n; ++i) {
            p->ram_slots.push_back(ptr + (size_t)i * sbytes);
            p->ram_slot_pin.push_back(pinned ? 1 : 0);
            p->ram_slot_p3.push_back(chunk_p3 ? 1 : 0);
            p->ram_slot_owner.push_back(-1);
        }
        if (chunk_p3) n_p3_slots += n; else n_iq2_slots += n;
        alloc_gb += (double)cb / 1e9;
    }
    p->n_pin_slots = 0;
    while (p->n_pin_slots < (int)p->ram_slot_pin.size() && p->ram_slot_pin[p->n_pin_slots] != 0) p->n_pin_slots++;
    p->clock_hand = 0;
    p->unpin_clock_hand = p->n_pin_slots;
    const char* mstr = (ram_mode == 1) ? "PLANAR3" : ((ram_mode == 2 && n_p3_slots > 0) ? "HYBRID(IQ2+P3)" : "IQ2");
    printf("[ExpertStore] Allocated %d %s RAM slots (IQ2=%d P3=%d, pin_slots=%d, %.2f GB, %.1f GB DMA-pinned) + %d staging (%.1f MB, pin=%s), stripe_f=%s\n",
           (int)p->ram_slots.size(), mstr, n_iq2_slots, n_p3_slots, p->n_pin_slots, alloc_gb, pinned_gb,
           n_staging, stage_bytes / 1e6, p->stage_pinned ? "YES" : "NO",
           p->h_stripe_f != INVALID_HANDLE_VALUE ? "ON" : "OFF");
    return true;
}

bool ExpertStore::is_p3_ram() const { return p && p->use_p3_ram; }
bool ExpertStore::is_ram_p3(int ram_slot) const {
    return p && ram_slot >= 0 && ram_slot < (int)p->ram_slot_p3.size() && p->ram_slot_p3[ram_slot] != 0;
}

static inline void pack_iq2_expert_p3(const uint8_t* g, const uint8_t* u, const uint8_t* d, uint8_t* dst) {
    static constexpr size_t N_MAT_BLKS = EXP_MAT_BYTES / 66ULL; // 46,080 blocks per matrix
    pack_iq2_to_p3((const block_iq2_xxs*)g, (block_iq2_p3*)(dst + 0 * P3_MAT_BYTES), N_MAT_BLKS);
    pack_iq2_to_p3((const block_iq2_xxs*)u, (block_iq2_p3*)(dst + 1 * P3_MAT_BYTES), N_MAT_BLKS);
    pack_iq2_to_p3((const block_iq2_xxs*)d, (block_iq2_p3*)(dst + 2 * P3_MAT_BYTES), N_MAT_BLKS);
}

bool ExpertStore::read_iq2_sync(int key, uint8_t* dst_exp_bytes) {
    if (key < 0 || key >= TOTAL_EXPS) return false;
    int il = key / MAX_EXPS, e = key % MAX_EXPS;
    submit_read_bank(1, il, e);
    wait_bank(1);
    auto ep = get_staged_bank(1, il, e);
    bool ok = (ep.gate != nullptr);
    if (ok) {
        memcpy(dst_exp_bytes + 0 * EXP_MAT_BYTES, ep.gate, EXP_MAT_BYTES);
        memcpy(dst_exp_bytes + 1 * EXP_MAT_BYTES, ep.up,   EXP_MAT_BYTES);
        memcpy(dst_exp_bytes + 2 * EXP_MAT_BYTES, ep.down, EXP_MAT_BYTES);
    }
    clear_bank(1);
    return ok;
}

void ExpertStore::pack_iq2_to_ram_slot(const uint8_t* iq2_exp_bytes, uint8_t* ram_slot_ptr, int ram_slot) {
    if (is_ram_p3(ram_slot)) {
        pack_iq2_expert_p3(iq2_exp_bytes, iq2_exp_bytes + EXP_MAT_BYTES, iq2_exp_bytes + 2 * EXP_MAT_BYTES, ram_slot_ptr);
    } else {
        p->fast_copy(ram_slot_ptr, iq2_exp_bytes, EXP_BYTES);
    }
}

void ExpertStore::set_fast_memcpy(FastMemcpyFn fn, void* ctx) {
    if (!p) return;
    p->fast_memcpy = fn;
    p->fast_memcpy_ctx = ctx;
}

void ExpertStore::shutdown() {
    if (!p) return;
    for (HANDLE h : p->h_shards) if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
    p->h_shards.clear();
    for (HANDLE h : p->h_shards_b1) if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
    p->h_shards_b1.clear();
    if (p->h_stripe_f != INVALID_HANDLE_VALUE) { CloseHandle(p->h_stripe_f); p->h_stripe_f = INVALID_HANDLE_VALUE; }
    if (p->h_stripe_f_b1 != INVALID_HANDLE_VALUE) { CloseHandle(p->h_stripe_f_b1); p->h_stripe_f_b1 = INVALID_HANDLE_VALUE; }
    if (p->h_engram != INVALID_HANDLE_VALUE) { CloseHandle(p->h_engram); p->h_engram = INVALID_HANDLE_VALUE; }
    if (p->iocp_bank[0]) { CloseHandle(p->iocp_bank[0]); p->iocp_bank[0] = nullptr; p->iocp_exp = nullptr; }
    if (p->iocp_bank[1]) { CloseHandle(p->iocp_bank[1]); p->iocp_bank[1] = nullptr; }
    if (p->iocp_eng) { CloseHandle(p->iocp_eng); p->iocp_eng = nullptr; }
    if (p->stage_mem) {
        if (p->stage_pinned) { cudaHostUnregister(p->stage_mem); p->stage_pinned = false; }
        VirtualFree(p->stage_mem, 0, MEM_RELEASE);
        p->stage_mem = nullptr;
    }
    if (p->eng_buf) { VirtualFree(p->eng_buf, 0, MEM_RELEASE); p->eng_buf = nullptr; }
    p->eng_cache.clear(); p->eng_cache.shrink_to_fit();
    for (size_t i = 0; i < p->ram_chunks.size(); ++i) {
        if (p->ram_chunk_pinned[i]) cudaHostUnregister(p->ram_chunks[i]);
        VirtualFree(p->ram_chunks[i], 0, MEM_RELEASE);
    }
    p->ram_chunks.clear(); p->ram_chunk_bytes.clear(); p->ram_chunk_pinned.clear();
    p->ram_slots.clear(); p->ram_slot_pin.clear(); p->ram_slot_p3.clear(); p->ram_slot_owner.clear();
    p->n_pin_slots = 0; p->clock_hand = 0; p->unpin_clock_hand = 0;
}

void ExpertStore::set_vram_resident(int layer, int exp, int8_t gpu_id, int32_t vram_slot,
                                    const uint8_t* d_gate, const uint8_t* d_up, const uint8_t* d_down) {
    int key = layer * MAX_EXPS + exp;
    auto& r = p->resident[key];
    r.gate = d_gate; r.up = d_up; r.down = d_down;
    r.tier = gpu_id; r.slot = vram_slot;
    if (gpu_id == 0 || gpu_id == 1) {
        if ((int)p->vram_owner[gpu_id].size() <= vram_slot) {
            p->vram_owner[gpu_id].resize(vram_slot + 1, -1);
            p->vram_base[gpu_id].resize(vram_slot + 1, nullptr);
        }
        p->vram_owner[gpu_id][vram_slot] = key;
        p->vram_base[gpu_id][vram_slot] = const_cast<uint8_t*>(d_gate);
        if (p->lfu_score[key] == 0) p->lfu_score[key] = 2; // initial warmth
    }
}

void ExpertStore::decay_lfu() {
    for (int k = 0; k < TOTAL_EXPS; ++k) p->lfu_score[k] >>= 1;
}

void ExpertStore::find_vram_swaps(int max_swaps, int min_margin, std::vector<VramSwap>& out) const {
    out.clear();
    if (max_swaps <= 0) return;
    // Collect hottest RAM experts
    struct Cand { int key; int slot; uint32_t sc; };
    std::vector<Cand> hot_ram;
    hot_ram.reserve(64);
    uint32_t min_vram_sc = UINT32_MAX;
    for (int g = 0; g < 2; ++g) {
        for (size_t s = 0; s < p->vram_owner[g].size(); ++s) {
            int k = p->vram_owner[g][s];
            if (k >= 0 && p->lfu_score[k] < min_vram_sc) min_vram_sc = p->lfu_score[k];
        }
    }
    if (min_vram_sc == UINT32_MAX) return;
    uint32_t thresh = min_vram_sc + (uint32_t)min_margin;
    for (size_t s = 0; s < p->ram_slot_owner.size(); ++s) {
        int k = p->ram_slot_owner[s];
        if (k >= 0 && p->lfu_score[k] >= thresh) hot_ram.push_back({k, (int)s, p->lfu_score[k]});
    }
    if (hot_ram.empty()) return;
    std::partial_sort(hot_ram.begin(), hot_ram.begin() + std::min((int)hot_ram.size(), max_swaps), hot_ram.end(),
                      [](const Cand& a, const Cand& b) { return a.sc > b.sc; });
    int n_cand = std::min((int)hot_ram.size(), max_swaps);

    // Collect coldest VRAM slots across GPU 0 (preferred!) and GPU 1
    struct VCand { int gpu; int slot; int key; uint32_t sc; };
    std::vector<VCand> cold_v;
    for (int g = 0; g < 2; ++g) {
        for (size_t s = 0; s < p->vram_owner[g].size(); ++s) {
            int k = p->vram_owner[g][s];
            if (k >= 0) cold_v.push_back({g, (int)s, k, p->lfu_score[k]});
        }
    }
    if (cold_v.empty()) return;
    std::partial_sort(cold_v.begin(), cold_v.begin() + std::min((int)cold_v.size(), n_cand), cold_v.end(),
                      [](const VCand& a, const VCand& b) {
                          if (a.sc != b.sc) return a.sc < b.sc;
                          return a.gpu < b.gpu; // prefer promoting to faster GPU 0 on ties
                      });
    int n_sw = std::min(n_cand, (int)cold_v.size());
    for (int i = 0; i < n_sw; ++i) {
        if (hot_ram[i].sc < cold_v[i].sc + (uint32_t)min_margin) break;
        VramSwap sw;
        sw.ram_key = hot_ram[i].key;
        sw.ram_slot = hot_ram[i].slot;
        sw.ram_ptr = p->ram_slots[sw.ram_slot];
        sw.vram_gpu = cold_v[i].gpu;
        sw.vram_slot = cold_v[i].slot;
        sw.vram_key = cold_v[i].key;
        sw.vram_ptr = p->vram_base[sw.vram_gpu][sw.vram_slot];
        out.push_back(sw);
    }
}

void ExpertStore::commit_vram_swap(const VramSwap& sw) {
    // ram_key moved into vram_ptr; vram_key moved into ram_ptr!
    bool sp3 = is_ram_p3(sw.ram_slot);
    size_t mb = sp3 ? P3_MAT_BYTES : EXP_MAT_BYTES;
    p->resident[sw.ram_key]  = {sw.vram_ptr, sw.vram_ptr + EXP_MAT_BYTES, sw.vram_ptr + 2 * EXP_MAT_BYTES, (int8_t)sw.vram_gpu, sw.vram_slot, false};
    p->resident[sw.vram_key] = {sw.ram_ptr,  sw.ram_ptr  + mb, sw.ram_ptr  + 2 * mb, 2, sw.ram_slot, sp3};
    p->vram_owner[sw.vram_gpu][sw.vram_slot] = sw.ram_key;
    p->ram_slot_owner[sw.ram_slot] = sw.vram_key;
    p->clock_ref[sw.vram_key] = 1;
}

int ExpertStore::promote_unpinned_to_pinned(int max_swaps, int min_margin, uint8_t* tmp_exp_buf) {
    const int n_ram = (int)p->ram_slots.size();
    const int n_pin = p->n_pin_slots;
    if (max_swaps <= 0 || !tmp_exp_buf || n_pin <= 0 || n_pin >= n_ram) return 0;

    // Find coldest pinned slot score first for fast early filtering
    uint32_t min_pin_sc = UINT32_MAX;
    for (int s = 0; s < n_pin; ++s) {
        int k = p->ram_slot_owner[s];
        uint32_t sc = (k >= 0) ? p->lfu_score[k] : 0u;
        if (sc < min_pin_sc) min_pin_sc = sc;
    }
    const uint32_t thr = min_pin_sc + (uint32_t)min_margin;
    struct Cand { int key; int slot; uint32_t sc; };
    std::vector<Cand> hot_u;
    hot_u.reserve(32);
    for (int s = n_pin; s < n_ram; ++s) {
        if (p->ram_slot_p3[s]) continue; // only compact IQ2 slots can swap 1:1 with pinned IQ2 slots
        int k = p->ram_slot_owner[s];
        if (k >= 0 && p->lfu_score[k] >= thr) hot_u.push_back({k, s, p->lfu_score[k]});
    }
    if (hot_u.empty()) return 0;
    int n_cand = std::min((int)hot_u.size(), max_swaps);
    std::partial_sort(hot_u.begin(), hot_u.begin() + n_cand, hot_u.end(),
                      [](const Cand& a, const Cand& b) { return a.sc > b.sc; });

    std::vector<Cand> cold_p;
    cold_p.reserve(n_pin);
    for (int s = 0; s < n_pin; ++s) {
        int k = p->ram_slot_owner[s];
        cold_p.push_back({k, s, (k >= 0) ? p->lfu_score[k] : 0u});
    }
    std::partial_sort(cold_p.begin(), cold_p.begin() + std::min((int)cold_p.size(), n_cand), cold_p.end(),
                      [](const Cand& a, const Cand& b) { return a.sc < b.sc; });

    int swapped = 0;
    for (int i = 0; i < n_cand && i < (int)cold_p.size(); ++i) {
        if (hot_u[i].sc < cold_p[i].sc + (uint32_t)min_margin) break;
        const int u_slot = hot_u[i].slot, p_slot = cold_p[i].slot;
        const int u_key  = hot_u[i].key,  p_key  = cold_p[i].key;
        uint8_t* u_ptr = p->ram_slots[u_slot];
        uint8_t* p_ptr = p->ram_slots[p_slot];
        if (p_key >= 0) {
            p->fast_copy(tmp_exp_buf, p_ptr, EXP_BYTES);
            p->fast_copy(p_ptr, u_ptr, EXP_BYTES);
            p->fast_copy(u_ptr, tmp_exp_buf, EXP_BYTES);
            p->ram_slot_owner[p_slot] = u_key;
            p->ram_slot_owner[u_slot] = p_key;
            p->resident[u_key] = {p_ptr, p_ptr + EXP_MAT_BYTES, p_ptr + 2 * EXP_MAT_BYTES, 2, p_slot, false};
            p->resident[p_key] = {u_ptr, u_ptr + EXP_MAT_BYTES, u_ptr + 2 * EXP_MAT_BYTES, 2, u_slot, false};
            p->clock_ref[u_key] = 1;
            p->clock_ref[p_key] = 1;
        } else {
            p->fast_copy(p_ptr, u_ptr, EXP_BYTES);
            p->ram_slot_owner[p_slot] = u_key;
            p->ram_slot_owner[u_slot] = -1;
            p->resident[u_key] = {p_ptr, p_ptr + EXP_MAT_BYTES, p_ptr + 2 * EXP_MAT_BYTES, 2, p_slot, false};
            p->clock_ref[u_key] = 1;
        }
        swapped++;
    }
    return swapped;
}

static inline int pick_clock_victim(std::vector<int>& owners, ExpertPtrs* resident, uint8_t* clock_ref,
                                    int lo, int hi, int& hand, int* out_evicted_key) {
    const int len = hi - lo;
    if (len <= 0) return -1;
    if (hand < lo || hand >= hi) hand = lo;
    for (int tries = 0; tries < len * 2 + 1; ++tries) {
        int s = hand;
        hand = (hand + 1 >= hi) ? lo : (hand + 1);
        int owner = owners[s];
        if (owner < 0) { *out_evicted_key = -1; return s; }
        if (clock_ref[owner] == 0) {
            *out_evicted_key = owner;
            resident[owner] = {};
            return s;
        }
        clock_ref[owner] = 0;
    }
    return -1;
}

// 2-tier admission: always admit newly hot experts into PINNED slots [0..n_pin) and demote evicted pinned victim into unpinned [n_pin..n_ram)!
static inline bool admit_ram_2tier(ExpertStore* self, std::vector<uint8_t*>& ram_slots, std::vector<int>& ram_slot_owner,
                                   ExpertPtrs* resident, uint8_t* clock_ref, int n_pin, int& pin_hand, int& unpin_hand,
                                   int key, const uint8_t* gate, const uint8_t* up, const uint8_t* down,
                                   ExpertStore::FastMemcpyFn fast_fn, void* fast_ctx) {
    auto fcpy = [&](void* d, const void* s, size_t nb) {
        if (fast_fn && nb >= 262144ULL) fast_fn(d, s, nb, fast_ctx);
        else memcpy(d, s, nb);
    };
    const int n_ram = (int)ram_slots.size();
    if (n_ram <= 0) return false;
    int victim_slot = -1, evicted_key = -1;
    if (n_pin > 0 && n_pin < n_ram) {
        victim_slot = pick_clock_victim(ram_slot_owner, resident, clock_ref, 0, n_pin, pin_hand, &evicted_key);
        if (victim_slot < 0) return false;
        if (evicted_key >= 0 && !self->is_ram_p3(victim_slot)) {
            int u_evicted = -1;
            int u_slot = pick_clock_victim(ram_slot_owner, resident, clock_ref, n_pin, n_ram, unpin_hand, &u_evicted);
            if (u_slot >= 0) {
                uint8_t* u_dst = ram_slots[u_slot];
                bool u_p3 = self->is_ram_p3(u_slot);
                size_t u_mb = u_p3 ? P3_MAT_BYTES : EXP_MAT_BYTES;
                self->pack_iq2_to_ram_slot(ram_slots[victim_slot], u_dst, u_slot);
                ram_slot_owner[u_slot] = evicted_key;
                resident[evicted_key] = {u_dst, u_dst + u_mb, u_dst + 2 * u_mb, 2, u_slot, u_p3};
                clock_ref[evicted_key] = 1;
            }
        }
    } else {
        victim_slot = pick_clock_victim(ram_slot_owner, resident, clock_ref, 0, n_ram, pin_hand, &evicted_key);
        if (victim_slot < 0) return false;
    }
    uint8_t* dst = ram_slots[victim_slot];
    bool sp3 = self->is_ram_p3(victim_slot);
    size_t mb = sp3 ? P3_MAT_BYTES : EXP_MAT_BYTES;
    if (sp3) {
        pack_iq2_expert_p3(gate, up, down, dst);
    } else if (up == gate + EXP_MAT_BYTES && down == gate + 2 * EXP_MAT_BYTES) {
        fcpy(dst, gate, EXP_BYTES);
    } else {
        fcpy(dst + 0 * EXP_MAT_BYTES, gate, EXP_MAT_BYTES);
        fcpy(dst + 1 * EXP_MAT_BYTES, up,   EXP_MAT_BYTES);
        fcpy(dst + 2 * EXP_MAT_BYTES, down, EXP_MAT_BYTES);
    }
    ram_slot_owner[victim_slot] = key;
    resident[key] = {dst, dst + mb, dst + 2 * mb, 2, victim_slot, sp3};
    clock_ref[key] = 1;
    return true;
}

bool ExpertStore::insert_ram(int layer, int exp, const uint8_t* gate, const uint8_t* up, const uint8_t* down, uint32_t init_lfu) {
    int key = layer * MAX_EXPS + exp;
    if (p->resident[key].tier >= 0) { p->lfu_score[key] += init_lfu; return true; }
    if (!admit_ram_2tier(this, p->ram_slots, p->ram_slot_owner, p->resident, p->clock_ref,
                         p->n_pin_slots, p->clock_hand, p->unpin_clock_hand, key, gate, up, down,
                         p->fast_memcpy, p->fast_memcpy_ctx)) return false;
    p->lfu_score[key] += init_lfu;
    return true;
}

void ExpertStore::add_lfu(int layer, int exp, uint32_t delta) {
    int key = layer * MAX_EXPS + exp;
    if (key >= 0 && key < TOTAL_EXPS) p->lfu_score[key] += delta;
}

bool ExpertStore::is_ram_pinned(int ram_slot) const {
    return ram_slot >= 0 && ram_slot < (int)p->ram_slot_pin.size() && p->ram_slot_pin[ram_slot] != 0;
}

bool ExpertStore::is_stage_pinned() const {
    return p && p->stage_pinned;
}

int ExpertStore::wait_next_staged(int bank, bool banked, ExpertPtrs* out_ptrs) {
    HANDLE iocp = banked ? p->iocp_bank[bank] : p->iocp_exp;
    int& pend = banked ? p->bank_pending[bank] : p->total_pending_ops;
    while (pend > 0) {
        DWORD nb = 0; ULONG_PTR ckey = 0; LPOVERLAPPED ov = nullptr;
        if (GetQueuedCompletionStatus(iocp, &nb, &ckey, &ov, INFINITE)) {
            pend--;
            if (ov) {
                IoReq* req = (IoReq*)ov;
                StageSlot& st = p->stages[req->stage_slot];
                if (--st.pending_ops == 0) {
                    if (out_ptrs) *out_ptrs = {st.gate, st.up, st.down, 3, req->stage_slot, false};
                    return st.key;
                }
            }
        }
    }
    return -1;
}

void ExpertStore::set_staging_bank(int bank) { (void)bank; }

void ExpertStore::submit_read_bank(int bank, int layer, int exp) {
    int key = layer * MAX_EXPS + exp;
    if (p->bank_map[bank].count(key)) return;
    if (p->bank_active[bank] >= p->bank_half) return;
    int sidx = bank * p->bank_half + (p->bank_active[bank]++);
    StageSlot& st = p->stages[sidx];
    st.key = key; st.pending_ops = 0;
    p->bank_map[bank][key] = sidx;
    const auto& dl = p->disk[key];
    int req_base = bank * (p->bank_half * 3 + 8);
    HANDLE hf = (bank == 0) ? p->h_stripe_f : p->h_stripe_f_b1;
    const auto& hs = (bank == 0) ? p->h_shards : p->h_shards_b1;
    if (dl.in_stripe_f && hf != INVALID_HANDLE_VALUE) {
        IoReq& req = p->io_reqs[req_base + (p->bank_io_cur[bank]++)];
        memset(&req.ov, 0, sizeof(OVERLAPPED));
        req.ov.Offset = (DWORD)(dl.stripe_f_off & 0xFFFFFFFFULL);
        req.ov.OffsetHigh = (DWORD)(dl.stripe_f_off >> 32);
        req.stage_slot = sidx; req.part = 3;
        ReadFile(hf, st.buf, (DWORD)EXP_ALIGNED, nullptr, &req.ov);
        st.gate = st.buf; st.up = st.buf + EXP_MAT_BYTES; st.down = st.buf + 2 * EXP_MAT_BYTES;
        st.pending_ops = 1;
        p->bank_pending[bank] += 1;
    } else {
        uint64_t packed[3] = {dl.gate_off, dl.up_off, dl.down_off};
        const uint8_t** dst_ptrs[3] = {&st.gate, &st.up, &st.down};
        for (int part = 0; part < 3; ++part) {
            int sh = (int)(packed[part] >> 56);
            uint64_t off = packed[part] & ((1ULL << 56) - 1);
            uint64_t a0 = off & ~4095ULL;
            uint64_t skip = off - a0;
            DWORD alen = (DWORD)(((skip + EXP_MAT_BYTES) + 4095ULL) & ~4095ULL);
            uint8_t* dst = st.buf + part * Impl::MAT_IO_STRIDE;
            *dst_ptrs[part] = dst + skip;
            IoReq& req = p->io_reqs[req_base + (p->bank_io_cur[bank]++)];
            memset(&req.ov, 0, sizeof(OVERLAPPED));
            req.ov.Offset = (DWORD)(a0 & 0xFFFFFFFFULL);
            req.ov.OffsetHigh = (DWORD)(a0 >> 32);
            req.stage_slot = sidx; req.part = part;
            ReadFile(hs[sh], dst, alen, nullptr, &req.ov);
            st.pending_ops++;
            p->bank_pending[bank] += 1;
        }
    }
}

void ExpertStore::wait_bank(int bank) {
    while (p->bank_pending[bank] > 0) {
        DWORD nb = 0; ULONG_PTR key = 0; LPOVERLAPPED ov = nullptr;
        if (GetQueuedCompletionStatus(p->iocp_bank[bank], &nb, &key, &ov, INFINITE)) {
            p->bank_pending[bank]--;
        }
    }
}

ExpertPtrs ExpertStore::get_staged_bank(int bank, int layer, int exp) const {
    int key = layer * MAX_EXPS + exp;
    auto it = p->bank_map[bank].find(key);
    if (it == p->bank_map[bank].end()) return {};
    const StageSlot& st = p->stages[it->second];
    return {st.gate, st.up, st.down, 3, it->second};
}

bool ExpertStore::is_staged_bank(int bank, int layer, int exp) const {
    int key = layer * MAX_EXPS + exp;
    return p->bank_map[bank].find(key) != p->bank_map[bank].end();
}

void ExpertStore::clear_bank(int bank) {
    p->bank_active[bank] = 0;
    p->bank_io_cur[bank] = 0;
    p->bank_map[bank].clear();
}

void ExpertStore::release_bank(int bank, bool allow_promote) {
    const int n_ram = (int)p->ram_slots.size();
    const int max_prom = allow_promote ? (((++p->rel_tick & 1) == 0) ? 1 : 0) : 0; // 1 every 2 layers -> <2.5ms/step, lands in PINNED!
    const uint32_t min_hits = 2u;
    int promoted = 0;
    if (n_ram > 0) {
        int base = bank * p->bank_half;
        for (int i = 0; i < p->bank_active[bank]; ++i) {
            const StageSlot& st = p->stages[base + i];
            int key = st.key;
            p->hit_count[key]++;
            p->lfu_score[key]++;
            if (promoted >= max_prom || p->resident[key].tier >= 0 || p->hit_count[key] < min_hits) continue;
            if (admit_ram_2tier(this, p->ram_slots, p->ram_slot_owner, p->resident, p->clock_ref,
                                p->n_pin_slots, p->clock_hand, p->unpin_clock_hand, key, st.gate, st.up, st.down,
                                p->fast_memcpy, p->fast_memcpy_ctx)) {
                p->st.ram_promotions++;
                promoted++;
            }
        }
    }
    clear_bank(bank);
}

int ExpertStore::preload_ram(const std::vector<std::pair<int,int>>& ranked_experts, int max_count) {
    int cap = (int)p->ram_slots.size();
    if (max_count >= 0 && max_count < cap) cap = max_count;
    int loaded = 0;
    // Use IOCP batches of 32 for fast parallel startup preload!
    std::vector<int> keys;
    for (auto& kv : ranked_experts) {
        if ((int)keys.size() >= cap) break;
        int key = kv.first * MAX_EXPS + kv.second;
        if (p->resident[key].tier >= 0) continue; // already in VRAM
        keys.push_back(key);
    }
    const int batch = std::min((int)p->stages.size(), 24);
    for (size_t i = 0; i < keys.size(); i += batch) {
        int n = (int)std::min((size_t)batch, keys.size() - i);
        for (int j = 0; j < n; ++j) {
            int key = keys[i + j];
            submit_read(key / MAX_EXPS, key % MAX_EXPS);
        }
        wait_all();
        bool batch_has_p3 = false;
        for (int j = 0; j < n; ++j) if (is_ram_p3(loaded + j)) { batch_has_p3 = true; break; }
        if (batch_has_p3) {
            int base_slot = loaded;
            loaded += n;
            std::atomic<int> cur{0};
            int n_th = std::min(16, n);
            std::vector<std::thread> ths;
            ths.reserve(n_th);
            for (int ti = 0; ti < n_th; ++ti) {
                ths.emplace_back([&]() {
                    while (true) {
                        int j = cur.fetch_add(1, std::memory_order_relaxed);
                        if (j >= n) break;
                        int key = keys[i + j];
                        auto ep = get_staged(key / MAX_EXPS, key % MAX_EXPS);
                        int slot = base_slot + j;
                        uint8_t* dst = p->ram_slots[slot];
                        bool sp3 = is_ram_p3(slot);
                        size_t mb = sp3 ? P3_MAT_BYTES : EXP_MAT_BYTES;
                        if (sp3) pack_iq2_expert_p3(ep.gate, ep.up, ep.down, dst);
                        else {
                            memcpy(dst + 0 * EXP_MAT_BYTES, ep.gate, EXP_MAT_BYTES);
                            memcpy(dst + 1 * EXP_MAT_BYTES, ep.up,   EXP_MAT_BYTES);
                            memcpy(dst + 2 * EXP_MAT_BYTES, ep.down, EXP_MAT_BYTES);
                        }
                        p->ram_slot_owner[slot] = key;
                        p->resident[key] = {dst, dst + mb, dst + 2 * mb, 2, slot, sp3};
                        p->hit_count[key] = 4;
                        p->clock_ref[key] = 1;
                    }
                });
            }
            for (auto& t : ths) t.join();
        } else {
            for (int j = 0; j < n; ++j) {
                int key = keys[i + j];
                auto ep = get_staged(key / MAX_EXPS, key % MAX_EXPS);
                int slot = loaded++;
                uint8_t* dst = p->ram_slots[slot];
                memcpy(dst + 0 * EXP_MAT_BYTES, ep.gate, EXP_MAT_BYTES);
                memcpy(dst + 1 * EXP_MAT_BYTES, ep.up,   EXP_MAT_BYTES);
                memcpy(dst + 2 * EXP_MAT_BYTES, ep.down, EXP_MAT_BYTES);
                p->ram_slot_owner[slot] = key;
                p->resident[key] = {dst, dst + EXP_MAT_BYTES, dst + 2 * EXP_MAT_BYTES, 2, slot, false};
                p->hit_count[key] = 4; // warm initial weight
                p->clock_ref[key] = 1;
            }
        }
        p->active_stages = 0;
        p->io_req_cursor = 0;
        p->staged_map.clear();
    }
    p->st.misses_ssd = 0; p->st.ssd_bytes_read = 0; p->st.ssd_wait_ms = 0;
    return loaded;
}

bool ExpertStore::is_resident(int layer, int exp) const {
    return p->resident[layer * MAX_EXPS + exp].tier >= 0;
}

int8_t ExpertStore::peek_tier(int layer, int exp) const {
    return p->resident[layer * MAX_EXPS + exp].tier;
}

ExpertPtrs ExpertStore::lookup(int layer, int exp) const {
    int key = layer * MAX_EXPS + exp;
    p->st.lookups++;
    const auto& r = p->resident[key];
    if (r.tier >= 0) {
        p->clock_ref[key] = 1;
        p->hit_count[key]++;
        p->lfu_score[key]++;
        if (r.tier == 0) p->st.hits_gpu0++;
        else if (r.tier == 1) p->st.hits_gpu1++;
        else p->st.hits_ram++;
        return r;
    }
    return {};
}

int ExpertStore::submit_read(int layer, int exp) {
    int key = layer * MAX_EXPS + exp;
    if (p->resident[key].tier >= 0) return -1;
    auto it = p->staged_map.find(key);
    if (it != p->staged_map.end()) return it->second;
    if (p->active_stages >= (int)p->stages.size()) return -1;

    int sidx = p->active_stages++;
    StageSlot& st = p->stages[sidx];
    st.key = key;
    st.pending_ops = 0;
    p->staged_map[key] = sidx;
    p->st.misses_ssd++;

    const auto& dl = p->disk[key];
    if (dl.in_stripe_f && p->h_stripe_f != INVALID_HANDLE_VALUE) {
        // Single 4KB-aligned contiguous read from F: (970 EVO Plus)!
        IoReq& req = p->io_reqs[p->io_req_cursor++];
        memset(&req.ov, 0, sizeof(OVERLAPPED));
        req.ov.Offset = (DWORD)(dl.stripe_f_off & 0xFFFFFFFFULL);
        req.ov.OffsetHigh = (DWORD)(dl.stripe_f_off >> 32);
        req.stage_slot = sidx; req.part = 3;
        BOOL ok = ReadFile(p->h_stripe_f, st.buf, (DWORD)EXP_ALIGNED, nullptr, &req.ov);
        if (!ok && GetLastError() != ERROR_IO_PENDING) {
            fprintf(stderr, "[ExpertStore] stripe_f ReadFile err=%lu\n", GetLastError());
        }
        st.gate = st.buf;
        st.up   = st.buf + EXP_MAT_BYTES;
        st.down = st.buf + 2 * EXP_MAT_BYTES;
        st.pending_ops = 1;
        p->total_pending_ops += 1;
        p->st.ssd_bytes_read += EXP_ALIGNED;
    } else {
        // 3 async Direct-I/O reads (gate, up, down) from D: (990 PRO)
        uint64_t packed[3] = {dl.gate_off, dl.up_off, dl.down_off};
        const uint8_t** dst_ptrs[3] = {&st.gate, &st.up, &st.down};
        for (int part = 0; part < 3; ++part) {
            int sh = (int)(packed[part] >> 56);
            uint64_t off = packed[part] & ((1ULL << 56) - 1);
            uint64_t a0 = off & ~4095ULL;
            uint64_t skip = off - a0;
            DWORD alen = (DWORD)(((skip + EXP_MAT_BYTES) + 4095ULL) & ~4095ULL);
            uint8_t* dst = st.buf + part * Impl::MAT_IO_STRIDE;
            *dst_ptrs[part] = dst + skip;

            IoReq& req = p->io_reqs[p->io_req_cursor++];
            memset(&req.ov, 0, sizeof(OVERLAPPED));
            req.ov.Offset = (DWORD)(a0 & 0xFFFFFFFFULL);
            req.ov.OffsetHigh = (DWORD)(a0 >> 32);
            req.stage_slot = sidx; req.part = part;
            BOOL ok = ReadFile(p->h_shards[sh], dst, alen, nullptr, &req.ov);
            if (!ok && GetLastError() != ERROR_IO_PENDING) {
                fprintf(stderr, "[ExpertStore] shard %d ReadFile err=%lu\n", sh, GetLastError());
            }
            st.pending_ops++;
            p->total_pending_ops++;
            p->st.ssd_bytes_read += alen;
        }
    }
    return sidx;
}

void ExpertStore::wait_all() {
    if (p->total_pending_ops <= 0) return;
    auto t0 = std::chrono::high_resolution_clock::now();
    while (p->total_pending_ops > 0) {
        DWORD nb = 0; ULONG_PTR key = 0; LPOVERLAPPED ov = nullptr;
        if (GetQueuedCompletionStatus(p->iocp_exp, &nb, &key, &ov, INFINITE)) {
            p->total_pending_ops--;
        }
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    p->st.ssd_wait_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
}

ExpertPtrs ExpertStore::get_staged(int layer, int exp) const {
    int key = layer * MAX_EXPS + exp;
    auto it = p->staged_map.find(key);
    if (it == p->staged_map.end()) return {};
    const StageSlot& st = p->stages[it->second];
    return {st.gate, st.up, st.down, 3, it->second};
}

void ExpertStore::release_staging() {
    // 2-hit admission into 2-tier PINNED-hot RAM arena (1 every 2 layers -> <2.5 ms/step!)
    const int n_ram = (int)p->ram_slots.size();
    int promoted_this_call = 0;
    const int max_prom = ((++p->rel_tick & 1) == 0) ? 1 : 0;
    const uint32_t min_hits = 2u;
    if (n_ram > 0) {
        for (int i = 0; i < p->active_stages; ++i) {
            const StageSlot& st = p->stages[i];
            int key = st.key;
            p->hit_count[key]++;
            p->lfu_score[key]++;
            if (p->resident[key].tier >= 0) continue;
            if (p->hit_count[key] < min_hits || promoted_this_call >= max_prom) continue;
            if (admit_ram_2tier(this, p->ram_slots, p->ram_slot_owner, p->resident, p->clock_ref,
                                p->n_pin_slots, p->clock_hand, p->unpin_clock_hand, key, st.gate, st.up, st.down,
                                p->fast_memcpy, p->fast_memcpy_ctx)) {
                p->st.ram_promotions++;
                promoted_this_call++;
            }
        }
    }
    p->active_stages = 0;
    p->io_req_cursor = 0;
    p->staged_map.clear();
}

void ExpertStore::engram_submit(const int32_t* row_ids, int n_rows) {
    p->eng_n_rows = 0;
    p->eng_n_pending = 0;
    if (p->h_engram == INVALID_HANDLE_VALUE || n_rows <= 0) return;
    n_rows = std::min(n_rows, Impl::MAX_ENG_ROWS);
    p->eng_n_rows = n_rows;

    // Tiny stack open-addressed table (1024 entries = 8 KB) to deduplicate duplicate misses within the same batch!
    int32_t b_key[1024];
    int16_t b_io[1024];
    memset(b_key, -1, sizeof(b_key));
    const bool has_cache = !p->eng_cache.empty();
    int n_io = 0;

    for (int i = 0; i < n_rows; ++i) {
        const int32_t rid = row_ids[i];
        if (has_cache) {
            const uint32_t cidx = Impl::eng_cache_idx(rid);
            if (p->eng_cache[cidx].row_id == rid) {
                p->eng_hit_slot[i] = (int32_t)cidx;
                p->eng_io_idx[i] = -1;
                continue;
            }
        }
        p->eng_hit_slot[i] = -1;
        uint32_t h = ((uint32_t)rid * 2654435761u) & 1023u;
        int found_io = -1;
        while (b_key[h] != -1) {
            if (b_key[h] == rid) { found_io = (int)b_io[h]; break; }
            h = (h + 1u) & 1023u;
        }
        if (found_io >= 0) {
            p->eng_io_idx[i] = found_io;
            continue;
        }
        const int io_k = n_io++;
        b_key[h] = rid;
        b_io[h] = (int16_t)io_k;
        p->eng_io_idx[i] = io_k;
        p->eng_io_rowids[io_k] = rid;

        uint64_t abs_off = p->engram_base_off + (uint64_t)rid * Q6K_ROW_BYTES;
        uint64_t a0 = abs_off & ~4095ULL;
        int skip = (int)(abs_off - a0);
        DWORD alen = (skip + Q6K_ROW_BYTES <= 4096) ? 4096u : 8192u;
        p->eng_skips[io_k] = skip;
        memset(&p->eng_ovs[io_k], 0, sizeof(OVERLAPPED));
        p->eng_ovs[io_k].Offset = (DWORD)(a0 & 0xFFFFFFFFULL);
        p->eng_ovs[io_k].OffsetHigh = (DWORD)(a0 >> 32);
        ReadFile(p->h_engram, p->eng_buf + (size_t)io_k * 8192ULL, alen, nullptr, &p->eng_ovs[io_k]);
    }
    p->eng_n_pending = n_io;
}

void ExpertStore::engram_wait_dequant(float* out_f32) {
    if (p->eng_n_rows <= 0) return;
    // 1. Dequantize all RAM-cached Engram hits FIRST (overlaps 100% with in-flight NVMe miss reads!)
    const bool has_cache = !p->eng_cache.empty();
    if (has_cache) {
        for (int i = 0; i < p->eng_n_rows; ++i) {
            const int32_t cs = p->eng_hit_slot[i];
            if (cs >= 0) {
                dequant_q6k_row_256(p->eng_cache[cs].q6k, out_f32 + (size_t)i * 256);
            }
        }
    }
    // 2. Wait ONLY for unique NVMe miss ops to complete
    int got = 0;
    while (got < p->eng_n_pending) {
        DWORD nb = 0; ULONG_PTR key = 0; LPOVERLAPPED ov = nullptr;
        if (GetQueuedCompletionStatus(p->iocp_eng, &nb, &key, &ov, INFINITE)) got++;
    }
    // 3. Dequantize all miss rows from staging buffer
    for (int i = 0; i < p->eng_n_rows; ++i) {
        const int32_t io_k = p->eng_io_idx[i];
        if (io_k >= 0) {
            const uint8_t* row_ptr = p->eng_buf + (size_t)io_k * 8192ULL + p->eng_skips[io_k];
            dequant_q6k_row_256(row_ptr, out_f32 + (size_t)i * 256);
        }
    }
    // 4. Populate RAM cache with newly read rows (safe even if two misses collide on the same cache slot!)
    if (has_cache) {
        for (int io_k = 0; io_k < p->eng_n_pending; ++io_k) {
            const int32_t rid = p->eng_io_rowids[io_k];
            const uint32_t cidx = Impl::eng_cache_idx(rid);
            p->eng_cache[cidx].row_id = rid;
            memcpy(p->eng_cache[cidx].q6k, p->eng_buf + (size_t)io_k * 8192ULL + p->eng_skips[io_k], Q6K_ROW_BYTES);
        }
    }
    p->eng_n_rows = 0;
    p->eng_n_pending = 0;
}

double ExpertStore::read_layer_range(int layer, int e0, int count, uint8_t* dst) {
    auto t0 = std::chrono::high_resolution_clock::now();
    // Submit up to 16 experts in flight at once across D: and F:
    const int win = std::min((int)p->stages.size(), 16);
    for (int i = 0; i < count; i += win) {
        int n = std::min(win, count - i);
        for (int j = 0; j < n; ++j) {
            int e = e0 + i + j;
            auto ep = lookup(layer, e);
            if (ep.tier == 2) {
                uint8_t* out = dst + (size_t)(i + j) * EXP_ALIGNED;
                memcpy(out + 0 * EXP_MAT_BYTES, ep.gate, EXP_MAT_BYTES);
                memcpy(out + 1 * EXP_MAT_BYTES, ep.up,   EXP_MAT_BYTES);
                memcpy(out + 2 * EXP_MAT_BYTES, ep.down, EXP_MAT_BYTES);
            } else if (ep.tier < 0) {
                submit_read(layer, e);
            }
        }
        wait_all();
        for (int j = 0; j < n; ++j) {
            int e = e0 + i + j;
            auto ep = get_staged(layer, e);
            if (ep.gate) {
                uint8_t* out = dst + (size_t)(i + j) * EXP_ALIGNED;
                memcpy(out + 0 * EXP_MAT_BYTES, ep.gate, EXP_MAT_BYTES);
                memcpy(out + 1 * EXP_MAT_BYTES, ep.up,   EXP_MAT_BYTES);
                memcpy(out + 2 * EXP_MAT_BYTES, ep.down, EXP_MAT_BYTES);
            }
        }
        p->active_stages = 0; p->io_req_cursor = 0; p->staged_map.clear();
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

bool ExpertStore::build_stripe_f(const ModelFiles& mf, const std::string& stripe_f_path,
                                 const std::vector<std::pair<int,int>>& cold_experts_for_f, std::string* err) {
    FILE* out = fopen(stripe_f_path.c_str(), "wb");
    if (!out) { if (err) *err = "Cannot create " + stripe_f_path; return false; }
    uint32_t cnt = (uint32_t)cold_experts_for_f.size();
    uint64_t hdr_bytes = 8 + 4 + (uint64_t)cnt * 12;
    uint64_t data_off = (hdr_bytes + 4095ULL) & ~4095ULL;
    fwrite("DS41STRP", 1, 8, out);
    fwrite(&cnt, 4, 1, out);
    for (uint32_t i = 0; i < cnt; ++i) {
        uint32_t key = (uint32_t)(cold_experts_for_f[i].first * MAX_EXPS + cold_experts_for_f[i].second);
        uint64_t off = data_off + (uint64_t)i * EXP_ALIGNED;
        fwrite(&key, 4, 1, out);
        fwrite(&off, 8, 1, out);
    }
    std::vector<uint8_t> pad((size_t)(data_off - hdr_bytes), 0);
    if (!pad.empty()) fwrite(pad.data(), 1, pad.size(), out);

    std::vector<uint8_t> buf(EXP_ALIGNED, 0);
    for (uint32_t i = 0; i < cnt; ++i) {
        int il = cold_experts_for_f[i].first, e = cold_experts_for_f[i].second;
        char ng[64], nu[64], nd[64];
        snprintf(ng, sizeof(ng), "blk.%d.ffn_gate_exps.weight", il);
        snprintf(nu, sizeof(nu), "blk.%d.ffn_up_exps.weight", il);
        snprintf(nd, sizeof(nd), "blk.%d.ffn_down_exps.weight", il);
        mf.read_tensor(*mf.find(ng), buf.data() + 0 * EXP_MAT_BYTES, (uint64_t)e * EXP_MAT_BYTES, EXP_MAT_BYTES);
        mf.read_tensor(*mf.find(nu), buf.data() + 1 * EXP_MAT_BYTES, (uint64_t)e * EXP_MAT_BYTES, EXP_MAT_BYTES);
        mf.read_tensor(*mf.find(nd), buf.data() + 2 * EXP_MAT_BYTES, (uint64_t)e * EXP_MAT_BYTES, EXP_MAT_BYTES);
        fwrite(buf.data(), 1, EXP_ALIGNED, out);
    }
    fclose(out);
    return true;
}

ExpertStore::Stats ExpertStore::stats() const { return p->st; }
void ExpertStore::reset_stats() { p->st = {}; }
int ExpertStore::ram_capacity() const { return (int)p->ram_slots.size(); }

}  // namespace ds41
