// Mistral 5 Nano engine: routed experts computed by CPU threads (AVX2), for the MoE layers whose experts stay in RAM.
#pragma once
#include <cstddef>
#include <cstdint>

namespace m5 {

constexpr int LAT = 768, HID = 4096, NEXP = 512, TOPK = 10;
// One expert in the engine's layout (both the CPU and the GPU kernels read it):
//   w1  [4096 rows][384 B]  MXFP4, row = 768 inputs, even element in the low nibble (as in the checkpoint)
//   s1  [1024][24][4]       E8M0 scale per 32 inputs, grouped by 4 rows: (row r, block b) at ((r/4) * 24 + b) * 4 + r%4
//   w2t [4096 cols][384 B]  w2 transposed: per intermediate column k the 768 outputs' nibbles (even output low)
//   s2t [128][768]          E8M0 scale of (output o, column block b)
// w2 is stored by column so that the ~90% zero intermediates (clamped squared ReLU) skip their column entirely.
constexpr size_t EX_W1 = (size_t)HID * LAT / 2, EX_S1 = (size_t)HID * LAT / 32;
constexpr size_t EX_W2 = (size_t)HID * LAT / 2, EX_S2 = (size_t)HID * LAT / 32;
constexpr size_t EX_BYTES = EX_W1 + EX_S1 + EX_W2 + EX_S2;  // 3,342,336
constexpr size_t EX_UP = EX_W1 + EX_S1;  // 1,671,168: the up part, what a GPU keeps of a hot expert
constexpr size_t EX_DN = EX_W2 + EX_S2;  // 1,671,168: the down part (w2t, s2t), always in RAM (read ~10%: sparse)
struct alignas(128) SeqLine { volatile uint32_t v; char pad[124]; };

// A token's quantized latent as exact integers, for the CPU's integer (AVX-VNNI) up-projection in quant mode: per block
// b of 32, x = x_int * 2^E_b with |x_int| < 2^18 (MXFP8 values: 4 significant bits within 2^18 of the block maximum),
// x_int = d2 * 2^14 + d1 * 2^7 + d0, d0 and d1 in [0, 127], d2 signed. Pair p = blocks 2p and 2p + 1. Written by the GPU.
struct alignas(32) XQ {
    int8_t E[LAT / 64][3][32];  // digit d of the even elements (element 2i at byte i) of block 2p (bytes 0-15), 2p+1 (16-31)
    int8_t O[LAT / 64][3][32];  // ... of the odd elements
    int32_t C[LAT / 64][8];     // 12 * sum of x_int over each dword lane's 8 elements (the weights are offset by +12)
    float S[LAT / 64][8];       // 2^(E_b - 1) per lane (block 2p in lanes 0-3, 2p+1 in 4-7)
};

// Exchange slot between the GPU running the model and an expert worker (CPU threads or the second GPU), in mapped
// pinned host memory. The GPU writes x/ids/w, then seq_in; the worker writes out, then seq_out (same value).
struct alignas(128) XSlot {
    volatile uint32_t seq_in;
    char pad0[124];
    volatile uint32_t seq_out;
    char pad1[124];
    SeqLine seq_hq[2];         // hot experts: GPU d has written its picks' activations (hq, hmask) for step seq - 1
    int ntok;                  // tokens in this step (1..MAXT)
    int pad3;
    unsigned long long t_in, t_out;  // worker GPU timestamps (diagnostics)
    uint32_t cpumask[4];       // CPU worker: per token, bit i = compute expert ids[t][i] into z[t][i] (the main GPU
                               // computes the others from VRAM copies and sums all ten in order)
    int xq_ok[4];              // per token: xq is valid (quant mode and every block representable)
    int pad2[18];
    int ids[4][16];            // per token: TOPK expert ids, ascending (the summation order)
    float w[4][16];            // per token: routing weights (renormalized x routed_scale)
    float x[4][LAT];           // per token: latent input, MXFP8-quantized (dequantized values)
    float out[4][LAT];         // per token: sum_e w_e * expert_e(x) (second GPU)
    float z[4][16][LAT];       // per token and expert position: expert_e(x), unweighted (CPU worker, cpumask bits)
    XQ xq[4];                  // per token: x in integer form (when xq_ok)
    // hot experts (up part in a GPU's VRAM): the up outputs after the activation and MXFP8, and per 32 rows a mask of
    // the nonzero ones (the CPU's down projection reads only those columns)
    float hq[4][TOPK][HID];
    uint32_t hmask[4][TOPK][HID / 32];
};
constexpr int MAXT = 4;

struct CpuLayer {
    const uint8_t* experts;    // whole-layer mode: NEXP * EX_BYTES (up and down parts adjacent); null in hot mode
    XSlot* slot;
    // hot mode: per expert, the up part in RAM (null: a GPU holds it, dev[e] = 0 or 1, and writes hq) and the down part
    const uint8_t* const* up = nullptr;
    const uint8_t* const* dn = nullptr;
    const int8_t* dev = nullptr;
};

// Starts the master thread (and workers) serving the layers' slots in order, forever, until cpu_stop().
// threads: total compute threads including the master. quant: MXFP8 requantization of the intermediate (the model's
// recipe; 0 = off for exactness checks).
void cpu_start(const CpuLayer* layers, int nlayers, int threads, int quant);
void cpu_stop();
void cpu_pause(bool on);  // put spinning worker threads to sleep during GPU-only prefill
// Hybrid prefill offload: compute low-pick cold experts on the 14 CPU threads concurrently with GPU prefill.
// Each PfCpuExp gives an expert's RAM pointers and its contiguous slice list[start .. start + n) of (tok * TOPK + slot) picks;
// outputs [LAT] for pick list[start + k] are written to out_z[(out_off + k) * LAT].
struct PfCpuExp {
    const uint8_t* up;
    const uint8_t* dn;
    int start, n, out_off;
};
void cpu_prefill_start(const PfCpuExp* exps, int ne, const int* list, const float* hlat, int ntok, float* out_z, int quant);
void cpu_prefill_wait();
// statistics since the last call: jobs served, mean busy time per job (us), mean gap between jobs (us)
void cpu_stats(int* jobs, double* busy_us, double* idle_us, int reset);
// For tests: computes one slot synchronously on the calling thread (no workers).
void cpu_compute_slot(const uint8_t* experts, XSlot* s, int quant);

}  // namespace m5
