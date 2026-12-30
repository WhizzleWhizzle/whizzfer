// Mistral 5 Nano engine: routed experts on CPU threads (AVX2 + FMA). See m5_cpu.h for the expert layout.
// Per request (one MoE layer, 1..4 tokens): phase A computes the up projections (768 -> 4096) of every distinct expert
// for the tokens routed to it, applies the clamped squared ReLU and the MXFP8 requantization; phase B accumulates
// w2's columns for the nonzero intermediates only. Work is split in fixed items whose partial sums are reduced by the
// master in a fixed order, so the result does not depend on thread timing.
#include "m5_cpu.h"
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <immintrin.h>
#include <windows.h>
#else
#include <x86intrin.h>
#include <pthread.h>
#include <sched.h>
#include <time.h>
#include <unistd.h>
static inline unsigned __popcnt(unsigned x) { return (unsigned)__builtin_popcount(x); }
#endif
#include <algorithm>
#include <atomic>
#include <thread>
#include <vector>
#include <cstring>
#include <cmath>
#include <cstdio>

namespace m5 {

static float SC[256];  // E8M0 code -> 2^(e-128): scale for the doubled E2M1 table below

static inline float bits_f(uint32_t b) { float f; memcpy(&f, &b, 4); return f; }
static inline uint32_t f_bits(float f) { uint32_t b; memcpy(&b, &f, 4); return b; }

// one MXFP4 row of 768 inputs (384 B, 24 scales) . xp (x permuted per 32: 16 evens, then 16 odds)
static inline float row_dot768(const uint8_t* q, const uint8_t* sc, const float* xp) {
    const __m128i LUT = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m4 = _mm_set1_epi8(0x0F);
    __m256 t0 = _mm256_setzero_ps(), t1 = _mm256_setzero_ps();
    for (int b = 0; b < LAT / 32; b += 2) {
        for (int u = 0; u < 2; u++) {
            const __m128i v = _mm_loadu_si128((const __m128i*)(q + (b + u) * 16));
            const __m128i lo = _mm_shuffle_epi8(LUT, _mm_and_si128(v, m4));
            const __m128i hi = _mm_shuffle_epi8(LUT, _mm_and_si128(_mm_srli_epi16(v, 4), m4));
            const float* xb = xp + (b + u) * 32;
            __m256 a = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), _mm256_loadu_ps(xb));
            a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), _mm256_loadu_ps(xb + 8), a);
            a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), _mm256_loadu_ps(xb + 16), a);
            a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), _mm256_loadu_ps(xb + 24), a);
            if (u == 0) t0 = _mm256_fmadd_ps(a, _mm256_broadcast_ss(&SC[sc[4 * b]]), t0);
            else t1 = _mm256_fmadd_ps(a, _mm256_broadcast_ss(&SC[sc[4 * (b + 1)]]), t1);
        }
    }
    t0 = _mm256_add_ps(t0, t1);
    __m128 r = _mm_add_ps(_mm256_castps256_ps128(t0), _mm256_extractf128_ps(t0, 1));
    r = _mm_hadd_ps(r, r);
    r = _mm_hadd_ps(r, r);
    return _mm_cvtss_f32(r);
}

// Bit-identical AVX2/AVX-VNNI helper: unsigned u8_a (in [0..24]) x signed s8_b (in [-64..64]) -> i32.
// Max pair sum is 2 * 24 * 64 = 3072 << 32767, so _mm256_maddubs_epi16 never saturates -> 100% bit-exact.
static inline __m256i dpbusd_epi32(__m256i acc, __m256i u8_a, __m256i s8_b) {
#if defined(__AVXVNNI__) || defined(__AVX512VNNI__) || (defined(_MSC_VER) && !defined(M5_NO_AVXVNNI))
    return _mm256_dpbusd_avx_epi32(acc, u8_a, s8_b);
#else
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i p = _mm256_maddubs_epi16(u8_a, s8_b);
    return _mm256_add_epi32(acc, _mm256_madd_epi16(p, ones));
#endif
}

// Exact integer up-projection of 4 rows (row0 % 4 == 0), quant mode: w = row0's 384 B, sg = the 4 rows' scales (s1 is
// grouped by 4 rows: [block][row]). Per block pair: unsigned (2w + 12) x signed digits of x_int with vpdpbusd, digits and
// offset combined into the exact integer sum of each lane's 8 products, then the 4 lanes of a block summed (hadd) and
// scaled into one float accumulator per (row, block parity): h = sum of even blocks + sum of odd blocks.
static inline void up4_vnni(const uint8_t* w, const uint8_t* sg, const XQ& q, float* h) {
    const __m256i LUT = _mm256_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
                                         12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0);
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    __m256 facc = _mm256_setzero_ps();
    for (int p = 0; p < LAT / 64; p++) {
        __m256i I[4];
        const __m256i E0 = _mm256_load_si256((const __m256i*)q.E[p][0]), E1 = _mm256_load_si256((const __m256i*)q.E[p][1]),
                      E2 = _mm256_load_si256((const __m256i*)q.E[p][2]);
        const __m256i O0 = _mm256_load_si256((const __m256i*)q.O[p][0]), O1 = _mm256_load_si256((const __m256i*)q.O[p][1]),
                      O2 = _mm256_load_si256((const __m256i*)q.O[p][2]);
        const __m256i C = _mm256_load_si256((const __m256i*)q.C[p]);
        for (int r = 0; r < 4; r++) {
            const __m256i v = _mm256_loadu_si256((const __m256i*)(w + r * (LAT / 2) + p * 32));
            const __m256i lo = _mm256_shuffle_epi8(LUT, _mm256_and_si256(v, m4));
            const __m256i hi = _mm256_shuffle_epi8(LUT, _mm256_and_si256(_mm256_srli_epi16(v, 4), m4));
            __m256i a0 = dpbusd_epi32(_mm256_setzero_si256(), lo, E0);
            __m256i a1 = dpbusd_epi32(_mm256_setzero_si256(), lo, E1);
            __m256i a2 = dpbusd_epi32(_mm256_setzero_si256(), lo, E2);
            a0 = dpbusd_epi32(a0, hi, O0);
            a1 = dpbusd_epi32(a1, hi, O1);
            a2 = dpbusd_epi32(a2, hi, O2);
            __m256i t = _mm256_add_epi32(_mm256_slli_epi32(a2, 7), a1);
            t = _mm256_add_epi32(_mm256_slli_epi32(t, 7), a0);
            I[r] = _mm256_sub_epi32(t, C);
        }
        const __m256i hh = _mm256_hadd_epi32(_mm256_hadd_epi32(I[0], I[1]), _mm256_hadd_epi32(I[2], I[3]));
        const __m256 sw = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(sg + p * 8))), 23));
        facc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(hh), _mm256_mul_ps(sw, _mm256_load_ps(q.S[p])), facc);
    }
    _mm_storeu_ps(h, _mm_add_ps(_mm256_castps256_ps128(facc), _mm256_extractf128_ps(facc, 1)));
}

static inline float fp8_rne(float v) {  // e4m3fn, nearest even, after clipping to +-448 (the reference's fp8())
    v = fminf(fmaxf(v, -448.f), 448.f);
    if (fabsf(v) < 0.015625f) return nearbyintf(v * 512.f) * (1.f / 512.f);
    uint32_t b = f_bits(v);
    b += 0x7FFFFu + ((b >> 20) & 1u);
    b &= 0xFFF00000u;
    return bits_f(b);
}

// 32 up outputs -> clamped squared ReLU -> MXFP8 (scale rule of the reference's mxfp8()) into out (natural order).
// tanh only for the positive outputs (the rest are 0 either way); the fp8 rounding is fp8_rne() in vector form.
static void act_requant32(const float* h, float* out, int quant) {
    alignas(32) float y[32];
    for (int i = 0; i < 32; i++) {
        float v = 0.f;
        if (h[i] > 0.f) {
            const float t = fmaxf(16.f * tanhf(h[i] / 16.f), 0.f);
            v = t * t;
        }
        y[i] = v;
    }
    __m256 am = _mm256_max_ps(_mm256_max_ps(_mm256_load_ps(y), _mm256_load_ps(y + 8)), _mm256_max_ps(_mm256_load_ps(y + 16), _mm256_load_ps(y + 24)));
    __m128 a4 = _mm_max_ps(_mm256_castps256_ps128(am), _mm256_extractf128_ps(am, 1));
    a4 = _mm_max_ps(a4, _mm_movehl_ps(a4, a4));
    a4 = _mm_max_ss(a4, _mm_shuffle_ps(a4, a4, 1));
    const float amax = _mm_cvtss_f32(a4);
    if (!quant) { memcpy(out, y, sizeof y); return; }
    const uint32_t bits = f_bits(amax * (1.f / 448.f));
    const int e = (bits >> 23) & 0xFF;
    const uint32_t m = bits & 0x7FFFFF;
    int e8 = e + ((m != 0) && (e != 0 || m > 0x400000));
    if (e8 > 254) e8 = 254;
    const float inv = e8 == 0 ? 0.f : bits_f((uint32_t)(254 - e8) << 23), sc = bits_f((uint32_t)e8 << 23);
    const __m256 vinv = _mm256_set1_ps(inv), vsc = _mm256_set1_ps(sc), lim = _mm256_set1_ps(448.f), sub_lim = _mm256_set1_ps(0.015625f);
    const __m256 k512 = _mm256_set1_ps(512.f), i512 = _mm256_set1_ps(1.f / 512.f);
    const __m256i rnd = _mm256_set1_epi32(0x7FFFF), one = _mm256_set1_epi32(1), keep = _mm256_set1_epi32((int)0xFFF00000u);
    for (int q = 0; q < 32; q += 8) {
        __m256 v = _mm256_mul_ps(_mm256_load_ps(y + q), vinv);  // >= 0
        v = _mm256_min_ps(v, lim);
        const __m256 sub = _mm256_mul_ps(_mm256_round_ps(_mm256_mul_ps(v, k512), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), i512);
        __m256i b = _mm256_castps_si256(v);
        b = _mm256_add_epi32(b, _mm256_add_epi32(rnd, _mm256_and_si256(_mm256_srli_epi32(b, 20), one)));
        const __m256 nrm = _mm256_castsi256_ps(_mm256_and_si256(b, keep));
        const __m256 r = _mm256_blendv_ps(nrm, sub, _mm256_cmp_ps(v, sub_lim, _CMP_LT_OQ));
        _mm256_storeu_ps(out + q, _mm256_mul_ps(r, vsc));
    }
}

// acc[768] += hk * column (384 B of nibbles, output o = 2j in the low nibble of byte j)
static inline void col_axpy(const uint8_t* col, float hk, float* acc) {
    const __m128i LUT = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m256 hv = _mm256_set1_ps(hk);
    for (int c = 0; c < LAT / 32; c++) {
        const __m128i v = _mm_loadu_si128((const __m128i*)(col + c * 16));
        const __m128i lo = _mm_shuffle_epi8(LUT, _mm_and_si128(v, m4));
        const __m128i hi = _mm_shuffle_epi8(LUT, _mm_and_si128(_mm_srli_epi16(v, 4), m4));
        const __m128i a = _mm_unpacklo_epi8(lo, hi), b = _mm_unpackhi_epi8(lo, hi);  // outputs 32c..+15, +16..+31
        float* p = acc + c * 32;
        _mm256_storeu_ps(p, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a)), hv, _mm256_loadu_ps(p)));
        _mm256_storeu_ps(p + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(a, 8))), hv, _mm256_loadu_ps(p + 8)));
        _mm256_storeu_ps(p + 16, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b)), hv, _mm256_loadu_ps(p + 16)));
        _mm256_storeu_ps(p + 24, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b, 8))), hv, _mm256_loadu_ps(p + 24)));
    }
}

constexpr int RB = HID / 32;    // up-row blocks of 32 (= one MXFP8 block of the intermediate)
constexpr int GA = 2;           // up-row blocks per phase-A item
constexpr int NGR = RB / GA;    // phase-A items (down partial sums) per cold expert use (64)
constexpr int OR = 64;          // phase-B (reduction) outputs per item
constexpr int NGD = 8;          // phase-A items (down partial sums) per hot expert use (keeps j.part small & B fast)
constexpr int RBD = RB / NGD;   // up-row blocks per such item (16)

struct Use { int t, i; };       // token t, position i in its (ascending) expert list
// an expert of the job: full (up and down from RAM, NGR items) or hot (hot = GPU 0/1 computed the up part and writes hq;
// down only, NGD items)
struct Unit { const uint8_t* up; const uint8_t* dn; int hot; int nuse; Use use[MAXT]; };

struct alignas(64) PadAtomic { std::atomic<int> v{0}; char pad[60]; };
struct Job {
    int quant = 1;
    int ntok = 0, nu = 0, npk = 0, nfull = 0, fuse_out = 0;  // fuse_out: all TOPK on CPU -> write weighted sum directly to slot->out[t]
    int pk_ng[MAXT][TOPK];        // unit item count (NGR or NGD) for token t, expert i (when fuse_out)
    uint32_t seq = 0;            // this job's exchange value (the GPUs post seq_hq = seq when their hq is written)
    Use pk[MAXT * TOPK];         // the CPU's (token, position) picks, grouped by unit (phase B order)
    int pku[MAXT * TOPK];        // unit of each pick
    PadAtomic udone[MAXT * TOPK];  // phase-A items finished per unit (a pick's B items wait for its unit's NGR)
    XSlot* slot = nullptr;
    Unit u[MAXT * TOPK];
    alignas(64) float xp[MAXT][LAT];                     // permuted inputs
    alignas(64) float part[MAXT][TOPK][NGR][LAT];        // down partial sums per group of GA up-row blocks
    // claim counters and completion counters on their own cache lines; completions are published once per thread
    alignas(64) std::atomic<int> next_a{0};
    // phase-B claims carry the job id (high 32 bits) and are taken by compare-and-swap: a worker that passed an
    // earlier job's phase-A barrier and was descheduled cannot claim a B item of a later job before its phase A is done
    alignas(64) std::atomic<uint64_t> next_b{0};
    std::atomic<uint32_t> id{0};
    alignas(64) std::atomic<int> done_a{0};
    alignas(64) std::atomic<int> done_b{0};
    alignas(64) int na = 0, nb = 0;
};

static inline int unit_items(const Job& j, int u) { return u < j.nfull ? NGR : NGD; }
static inline int item_unit(const Job& j, int c, int* g) {
    if (c < j.nfull * NGR) { *g = c % NGR; return c / NGR; }
    c -= j.nfull * NGR;
    *g = c % NGD;
    return j.nfull + c / NGD;
}

// dn = the expert's down part (w2t, then s2t)
static inline void prefetch_down(const uint8_t* dn, int rb, uint32_t m) {
    const uint8_t* w2 = dn;
    while (m) {
        const uint8_t* col = w2 + (size_t)(rb * 32 + (int)_tzcnt_u32(m)) * (LAT / 2);
        m &= m - 1;
        for (int l = 0; l < LAT / 2; l += 64) _mm_prefetch((const char*)col + l, _MM_HINT_T0);
    }
    const uint8_t* s2 = w2 + EX_W2 + (size_t)rb * LAT;
    for (int l = 0; l < LAT; l += 64) _mm_prefetch((const char*)s2 + l, _MM_HINT_T0);
}

// P[o] (=, or += when add) 2^(s2t[rb][o] - 128) * sum over r in m of h[r] * w2(o, rb * 32 + r), r ascending
static void down_block(const uint8_t* dn, int rb, const float* h, uint32_t m, float* P, bool add) {
    const uint8_t* w2 = dn;
    const uint8_t* s2 = w2 + EX_W2 + (size_t)rb * LAT;
    const uint8_t* cols[32];
    float hv[32];
    int n = 0;
    while (m) {
        const int r = (int)_tzcnt_u32(m);
        m &= m - 1;
        cols[n] = w2 + (size_t)(rb * 32 + r) * (LAT / 2);
        hv[n++] = h[r];
    }
    const __m128i LUT = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m256i one = _mm256_set1_epi32(1);
    for (int oc = 0; oc < LAT; oc += 64) {
        __m256 acc[8];
        for (int q = 0; q < 8; q++) acc[q] = _mm256_setzero_ps();
        for (int x = 0; x < n; x++) {
            const __m256 hb = _mm256_set1_ps(hv[x]);
            const uint8_t* col = cols[x] + oc / 2;
            for (int h4 = 0; h4 < 2; h4++) {  // 16 bytes = 32 outputs
                const __m128i v = _mm_load_si128((const __m128i*)(col + h4 * 16));
                const __m128i lo = _mm_shuffle_epi8(LUT, _mm_and_si128(v, m4));
                const __m128i hi = _mm_shuffle_epi8(LUT, _mm_and_si128(_mm_srli_epi16(v, 4), m4));
                const __m128i a = _mm_unpacklo_epi8(lo, hi), bb = _mm_unpackhi_epi8(lo, hi);
                acc[h4 * 4 + 0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a)), hb, acc[h4 * 4 + 0]);
                acc[h4 * 4 + 1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(a, 8))), hb, acc[h4 * 4 + 1]);
                acc[h4 * 4 + 2] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bb)), hb, acc[h4 * 4 + 2]);
                acc[h4 * 4 + 3] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(bb, 8))), hb, acc[h4 * 4 + 3]);
            }
        }
        // scales 2^(e-128) of the doubled E2M1 table: float bits (e - 1) << 23 (e < 2 would be subnormal: flushed, as DAZ)
        for (int q = 0; q < 8; q++) {
            const __m256i e = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(s2 + oc + q * 8)));
            const __m256 sc = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_max_epi32(_mm256_sub_epi32(e, one), _mm256_setzero_si256()), 23));
            float* d = P + oc + q * 8;
            _mm256_store_ps(d, add ? _mm256_fmadd_ps(acc[q], sc, _mm256_load_ps(d)) : _mm256_mul_ps(acc[q], sc));
        }
    }
}

// Fused multi-token down_block for K in 2..MAXT sharing the same expert: reads each needed w2 column ONCE from RAM
// and updates every token whose mask has that column nonzero (exact same per-token accumulation order as down_block).
static void down_block_multi(const uint8_t* dn, int rb, const float* const* hs, const uint32_t* ms,
                             float* const* Ps, bool* any, int nuse) {
    const uint8_t* w2 = dn;
    const uint8_t* s2 = w2 + EX_W2 + (size_t)rb * LAT;
    uint32_t um = 0;
    for (int k = 0; k < nuse; k++) um |= ms[k];
    if (!um) return;
    const uint8_t* cols[32];
    float hv[32][MAXT];
    uint8_t kbits[32];
    int n = 0;
    while (um) {
        const int r = (int)_tzcnt_u32(um);
        um &= um - 1;
        cols[n] = w2 + (size_t)(rb * 32 + r) * (LAT / 2);
        uint8_t kb = 0;
        for (int k = 0; k < nuse; k++) {
            if ((ms[k] >> r) & 1u) { hv[n][k] = hs[k][r]; kb |= (uint8_t)(1u << k); }
            else hv[n][k] = 0.f;
        }
        kbits[n++] = kb;
    }
    const __m128i LUT = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m256i one = _mm256_set1_epi32(1);
    if (nuse == 2) {
        for (int oc = 0; oc < LAT; oc += 32) {
            __m256 a0[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
            __m256 a1[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
            for (int x = 0; x < n; x++) {
                const __m128i v = _mm_load_si128((const __m128i*)(cols[x] + oc / 2));
                const __m128i lo = _mm_shuffle_epi8(LUT, _mm_and_si128(v, m4));
                const __m128i hi = _mm_shuffle_epi8(LUT, _mm_and_si128(_mm_srli_epi16(v, 4), m4));
                const __m128i a = _mm_unpacklo_epi8(lo, hi), bb = _mm_unpackhi_epi8(lo, hi);
                const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a));
                const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(a, 8)));
                const __m256 w2v = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bb));
                const __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(bb, 8)));
                const uint8_t kb = kbits[x];
                if (kb & 1) {
                    const __m256 hb = _mm256_set1_ps(hv[x][0]);
                    a0[0] = _mm256_fmadd_ps(w0, hb, a0[0]); a0[1] = _mm256_fmadd_ps(w1, hb, a0[1]);
                    a0[2] = _mm256_fmadd_ps(w2v, hb, a0[2]); a0[3] = _mm256_fmadd_ps(w3, hb, a0[3]);
                }
                if (kb & 2) {
                    const __m256 hb = _mm256_set1_ps(hv[x][1]);
                    a1[0] = _mm256_fmadd_ps(w0, hb, a1[0]); a1[1] = _mm256_fmadd_ps(w1, hb, a1[1]);
                    a1[2] = _mm256_fmadd_ps(w2v, hb, a1[2]); a1[3] = _mm256_fmadd_ps(w3, hb, a1[3]);
                }
            }
            for (int q = 0; q < 4; q++) {
                const __m256i e = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(s2 + oc + q * 8)));
                const __m256 sc = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_max_epi32(_mm256_sub_epi32(e, one), _mm256_setzero_si256()), 23));
                if (ms[0]) {
                    float* d = Ps[0] + oc + q * 8;
                    _mm256_store_ps(d, any[0] ? _mm256_fmadd_ps(a0[q], sc, _mm256_load_ps(d)) : _mm256_mul_ps(a0[q], sc));
                }
                if (ms[1]) {
                    float* d = Ps[1] + oc + q * 8;
                    _mm256_store_ps(d, any[1] ? _mm256_fmadd_ps(a1[q], sc, _mm256_load_ps(d)) : _mm256_mul_ps(a1[q], sc));
                }
            }
        }
    } else {
        for (int oc = 0; oc < LAT; oc += 16) {
            __m256 acc[MAXT][2];
            for (int k = 0; k < nuse; k++) { acc[k][0] = _mm256_setzero_ps(); acc[k][1] = _mm256_setzero_ps(); }
            for (int x = 0; x < n; x++) {
                const __m128i v = _mm_loadl_epi64((const __m128i*)(cols[x] + oc / 2));
                const __m128i lo = _mm_shuffle_epi8(LUT, _mm_and_si128(v, m4));
                const __m128i hi = _mm_shuffle_epi8(LUT, _mm_and_si128(_mm_srli_epi16(v, 4), m4));
                const __m128i a = _mm_unpacklo_epi8(lo, hi);
                const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a));
                const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(a, 8)));
                const uint8_t kb = kbits[x];
                for (int k = 0; k < nuse; k++)
                    if ((kb >> k) & 1) {
                        const __m256 hb = _mm256_set1_ps(hv[x][k]);
                        acc[k][0] = _mm256_fmadd_ps(w0, hb, acc[k][0]);
                        acc[k][1] = _mm256_fmadd_ps(w1, hb, acc[k][1]);
                    }
            }
            for (int q = 0; q < 2; q++) {
                const __m256i e = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(s2 + oc + q * 8)));
                const __m256 sc = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_max_epi32(_mm256_sub_epi32(e, one), _mm256_setzero_si256()), 23));
                for (int k = 0; k < nuse; k++)
                    if (ms[k]) {
                        float* d = Ps[k] + oc + q * 8;
                        _mm256_store_ps(d, any[k] ? _mm256_fmadd_ps(acc[k][q], sc, _mm256_load_ps(d)) : _mm256_mul_ps(acc[k][q], sc));
                    }
            }
        }
    }
    for (int k = 0; k < nuse; k++) if (ms[k]) any[k] = true;
}

// up rows of GA blocks (all uses), then their down contributions: no barrier between up and down, and each needed
// w2 column is read whole by one core (prefetched while the next block's up rows are computed)
// per-thread diagnostics (TSC ticks): wake latency, phase A work (of which up, activation, down), barrier wait, phase B
struct alignas(64) TStat { unsigned long long wake, a, an, bar, b, bn, jobs, up, act, dn, wt, dn_nz, dn_rows; };
static TStat g_ts[20];

static const bool g_check_int = getenv("M5_CHECK_INT") != nullptr;  // debug: integer kernel vs float kernel per row
static std::atomic<long long> g_chk_rows{0}, g_chk_bad{0};
static std::atomic<uint64_t> g_chk_worst{0};  // max relative difference (float bits)

// hot expert: the down projection of row blocks [g * RBD, (g + 1) * RBD) from the GPU's activations (waits for them)
static void phase_d_item(Job& j, const Unit& u, int g, TStat& ts) {
    const volatile uint32_t* sq = &j.slot->seq_hq[u.hot].v;
    if (*sq != j.seq) {
        const unsigned long long w0 = __rdtsc();
        while (*sq != j.seq) _mm_pause();
        ts.wt += __rdtsc() - w0;
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    const unsigned long long c3 = __rdtsc();
    const int rb0 = g * RBD, rb1 = rb0 + RBD;
    if (u.nuse == 1) {
        const Use& us = u.use[0];
        const float* H = j.slot->hq[us.t][us.i];
        const uint32_t* M = j.slot->hmask[us.t][us.i];
        float* P = j.part[us.t][us.i][g];
        bool any = false;
        unsigned long long nz = 0;
        for (int p = rb0; p < rb0 + 2 && p < rb1; p++) if (M[p]) prefetch_down(u.dn, p, M[p]);
        for (int rb = rb0; rb < rb1; rb++) {
            if (rb + 2 < rb1 && M[rb + 2]) prefetch_down(u.dn, rb + 2, M[rb + 2]);
            if (M[rb]) { down_block(u.dn, rb, H + rb * 32, M[rb], P, any); any = true; nz += __popcnt(M[rb]); }
        }
        ts.dn_nz += nz;
        ts.dn_rows += RBD * 32;
        if (!any) memset(P, 0, LAT * sizeof(float));
    } else {
        const float* H[MAXT];
        const uint32_t* M[MAXT];
        float* P[MAXT];
        bool any[MAXT] = {};
        for (int k = 0; k < u.nuse; k++) {
            const Use& us = u.use[k];
            H[k] = j.slot->hq[us.t][us.i];
            M[k] = j.slot->hmask[us.t][us.i];
            P[k] = j.part[us.t][us.i][g];
        }
        auto umask_at = [&](int rb) {
            uint32_t um = 0;
            for (int k = 0; k < u.nuse; k++) um |= M[k][rb];
            return um;
        };
        for (int p = rb0; p < rb0 + 2 && p < rb1; p++) { const uint32_t um = umask_at(p); if (um) prefetch_down(u.dn, p, um); }
        unsigned long long nz = 0;
        for (int rb = rb0; rb < rb1; rb++) {
            if (rb + 2 < rb1) { const uint32_t um2 = umask_at(rb + 2); if (um2) prefetch_down(u.dn, rb + 2, um2); }
            const float* hs[MAXT];
            uint32_t ms[MAXT];
            uint32_t um = 0;
            for (int k = 0; k < u.nuse; k++) { hs[k] = H[k] + rb * 32; ms[k] = M[k][rb]; um |= ms[k]; nz += __popcnt(ms[k]); }
            if (um) down_block_multi(u.dn, rb, hs, ms, P, any, u.nuse);
        }
        ts.dn_nz += nz;
        ts.dn_rows += (unsigned long long)u.nuse * RBD * 32;
        for (int k = 0; k < u.nuse; k++) if (!any[k]) memset(P[k], 0, LAT * sizeof(float));
    }
    ts.dn += __rdtsc() - c3;
}

static inline void up4_vnni_batch(const uint8_t* w, const uint8_t* sg, const XQ* xqs, const int* toks, int kn, float (*h_all)[32], int r_off);

static void phase_a_item(Job& j, int c, TStat& ts) {
    int g;
    const int ui = item_unit(j, c, &g);
    const Unit& u = j.u[ui];
    if (u.hot >= 0) { phase_d_item(j, u, g, ts); return; }
    const uint8_t* q = u.up;
    const uint8_t* s = q + EX_W1;
    bool all_xq = u.nuse >= 2 && !g_check_int;
    if (all_xq) for (int k = 0; k < u.nuse; k++) if (!j.slot->xq_ok[u.use[k].t]) all_xq = false;
    if (all_xq) {
        int toks[MAXT];
        float* P[MAXT];
        bool any[MAXT] = {};
        for (int k = 0; k < u.nuse; k++) { toks[k] = u.use[k].t; P[k] = j.part[u.use[k].t][u.use[k].i][g]; }
        alignas(32) float hq[GA][MAXT][32];
        uint32_t mk[GA][MAXT];
        uint32_t um[GA] = {};
        for (int b = 0; b < GA; b++) {
            const int rb = g * GA + b;
            alignas(32) float h_all[MAXT][32];
            const unsigned long long c0 = __rdtsc();
            for (int r = 0; r < 32; r += 4) {
                const int row = rb * 32 + r;
                up4_vnni_batch(q + (size_t)row * (LAT / 2), s + (size_t)(row >> 2) * (LAT / 32) * 4, j.slot->xq, toks, u.nuse, h_all, r);
            }
            const unsigned long long c1 = __rdtsc();
            for (int k = 0; k < u.nuse; k++) {
                act_requant32(h_all[k], hq[b][k], j.quant);
                uint32_t m = 0;
                for (int r = 0; r < 32; r++) m |= (uint32_t)(hq[b][k][r] != 0.f) << r;
                mk[b][k] = m;
                um[b] |= m;
            }
            if (um[b]) prefetch_down(u.dn, rb, um[b]);
            const unsigned long long c2 = __rdtsc();
            ts.up += c1 - c0; ts.act += c2 - c1;
        }
        const unsigned long long c3 = __rdtsc();
        for (int b = 0; b < GA; b++)
            if (um[b]) {
                const float* hs[MAXT];
                for (int k = 0; k < u.nuse; k++) hs[k] = hq[b][k];
                down_block_multi(u.dn, g * GA + b, hs, mk[b], P, any, u.nuse);
            }
        for (int k = 0; k < u.nuse; k++) if (!any[k]) memset(P[k], 0, LAT * sizeof(float));
        ts.dn += __rdtsc() - c3;
        return;
    }
    for (int k = 0; k < u.nuse; k++) {
        const Use& us = u.use[k];
        alignas(32) float hq[GA][32];
        uint32_t mk[GA];
        for (int b = 0; b < GA; b++) {
            const int rb = g * GA + b;
            alignas(16) float h[32];
            const unsigned long long c0 = __rdtsc();
            if (j.slot->xq_ok[us.t]) {
                const XQ& xq = j.slot->xq[us.t];
                for (int r = 0; r < 32; r += 4) {
                    const int row = rb * 32 + r;
                    up4_vnni(q + (size_t)row * (LAT / 2), s + (size_t)(row >> 2) * (LAT / 32) * 4, xq, h + r);
                }
                if (g_check_int) {
                    alignas(64) float xp[LAT];
                    for (int b = 0; b < LAT / 32; b++)
                        for (int i = 0; i < 32; i++) xp[b * 32 + (i & 1) * 16 + (i >> 1)] = j.slot->x[us.t][b * 32 + i];
                    for (int r = 0; r < 32; r++) {
                        const int row = rb * 32 + r;
                        const float f = row_dot768(q + (size_t)row * (LAT / 2), s + (size_t)(row >> 2) * (LAT / 32) * 4 + (row & 3), xp);
                        // magnitude scale: sum |w x| bounded by 6 * scale * sum|x| per block; use |f| + 1e-3 as the floor
                        const float rel = fabsf(f - h[r]) / (fabsf(f) + 1e-3f);
                        g_chk_rows++;
                        if (rel > 1e-4f) g_chk_bad++;
                        uint64_t old = g_chk_worst.load();
                        const uint64_t nb = f_bits(rel);
                        while (nb > old && !g_chk_worst.compare_exchange_weak(old, nb)) {}
                    }
                }
            } else
                for (int r = 0; r < 32; r++) {
                    const int row = rb * 32 + r;
                    h[r] = row_dot768(q + (size_t)row * (LAT / 2), s + (size_t)(row >> 2) * (LAT / 32) * 4 + (row & 3), j.xp[us.t]);
                }
            const unsigned long long c1 = __rdtsc();
            act_requant32(h, hq[b], j.quant);
            uint32_t m = 0;
            for (int r = 0; r < 32; r++) m |= (uint32_t)(hq[b][r] != 0.f) << r;
            mk[b] = m;
            prefetch_down(u.dn, rb, m);
            const unsigned long long c2 = __rdtsc();
            ts.up += c1 - c0; ts.act += c2 - c1;
        }
        const unsigned long long c3 = __rdtsc();
        float* P = j.part[us.t][us.i][g];
        bool any = false;
        for (int b = 0; b < GA; b++)
            if (mk[b]) { down_block(u.dn, g * GA + b, hq[b], mk[b], P, any); any = true; }
        if (!any) memset(P, 0, LAT * sizeof(float));
        ts.dn += __rdtsc() - c3;
    }
}

// Fused reduction (EX_HOT: all TOPK experts on CPU): slot->out[t][o0..+OR) = sum_{i=0..TOPK-1} w[t][i] * sum_g part[t][i][g][o]
// Uses mul + add in ascending expert order -> bit-identical to GPU k_exp_combine, with 10x less PCIe & phase-B traffic.
static void phase_b_fused(Job& j, int c) {
    const int t = c / (LAT / OR);
    const int o0 = (c % (LAT / OR)) * OR;
    __m256 acc[OR / 8];
    for (int q = 0; q < OR / 8; q++) acc[q] = _mm256_setzero_ps();
    for (int i = 0; i < TOPK; i++) {
        const int ng = j.pk_ng[t][i];
        const float* P = j.part[t][i][0] + o0;
        __m256 z[OR / 8];
        for (int q = 0; q < OR / 8; q++) z[q] = _mm256_load_ps(P + q * 8);
        P += LAT;
        for (int g = 1; g < ng; g++, P += LAT)
            for (int q = 0; q < OR / 8; q++) z[q] = _mm256_add_ps(z[q], _mm256_load_ps(P + q * 8));
        const __m256 wv = _mm256_set1_ps(j.slot->w[t][i]);
        for (int q = 0; q < OR / 8; q++) acc[q] = _mm256_add_ps(acc[q], _mm256_mul_ps(wv, z[q]));
    }
    float* d = (float*)&j.slot->out[t][o0];
    for (int q = 0; q < OR / 8; q++) _mm256_storeu_ps(d + q * 8, acc[q]);
}

// z[t][i][o] = sum over groups (ascending) of the partial sums, for one pick and OR outputs (the GPU applies the weights)
static void phase_b_item(Job& j, int c) {
    const Use& p = j.pk[c / (LAT / OR)];
    const int ng = unit_items(j, j.pku[c / (LAT / OR)]);
    const int o0 = (c % (LAT / OR)) * OR;
    __m256 z[OR / 8];
    for (int q = 0; q < OR / 8; q++) z[q] = _mm256_setzero_ps();
    const float* P = j.part[p.t][p.i][0] + o0;
    for (int g = 0; g < ng; g++, P += LAT)
        for (int q = 0; q < OR / 8; q++) z[q] = _mm256_add_ps(z[q], _mm256_load_ps(P + q * 8));
    float* d = (float*)&j.slot->z[p.t][p.i][o0];
    for (int q = 0; q < OR / 8; q++) _mm256_storeu_ps(d + q * 8, z[q]);
}

static std::atomic<unsigned long long> g_gen_tsc{0};
static std::atomic<long long> g_stale{0};
static std::atomic<long long> g_tok_int{0}, g_tok_flt{0};  // tokens per job through the integer / float up kernel  // B loops that met a later job's claim counter (the guarded race)

static void run_phases(Job& j, int cpu) {
    const uint32_t my = j.id.load(std::memory_order_acquire);
    TStat& ts = g_ts[cpu];
    unsigned long long t0 = __rdtsc();
    ts.wake += t0 - g_gen_tsc.load(std::memory_order_relaxed);
    ts.jobs++;
    int n = 0;
    for (int c; (c = j.next_a.fetch_add(1, std::memory_order_relaxed)) < j.na; n++) {
        phase_a_item(j, c, ts);
        int g;
        j.udone[item_unit(j, c, &g)].v.fetch_add(1, std::memory_order_release);
    }
    if (n) j.done_a.fetch_add(n, std::memory_order_release);
    unsigned long long t1 = __rdtsc(), spin = 0;
    ts.a += t1 - t0; ts.an += n;
    // phase B: in fuse_out mode wait for phase A to complete, then reduce 10x fewer items directly into slot->out[t]
    n = 0;
    if (j.fuse_out) {
        if (j.done_a.load(std::memory_order_acquire) < j.na) {
            const unsigned long long s0 = __rdtsc();
            while (j.done_a.load(std::memory_order_acquire) < j.na) _mm_pause();
            spin += __rdtsc() - s0;
        }
        uint64_t v = j.next_b.load(std::memory_order_acquire);
        while ((uint32_t)(v >> 32) == my && (int)(uint32_t)v < j.nb)
            if (j.next_b.compare_exchange_weak(v, v + 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
                phase_b_fused(j, (int)(uint32_t)v);
                n++;
                v = j.next_b.load(std::memory_order_acquire);
            }
        if ((uint32_t)(v >> 32) != my) g_stale++;
    } else {
        uint64_t v = j.next_b.load(std::memory_order_acquire);
        while ((uint32_t)(v >> 32) == my && (int)(uint32_t)v < j.nb)
            if (j.next_b.compare_exchange_weak(v, v + 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
                const int c = (int)(uint32_t)v;
                const int pu = j.pku[c / (LAT / OR)], need = unit_items(j, pu);
                const std::atomic<int>& ud = j.udone[pu].v;
                if (ud.load(std::memory_order_acquire) < need) {
                    const unsigned long long s0 = __rdtsc();
                    while (ud.load(std::memory_order_acquire) < need) _mm_pause();
                    spin += __rdtsc() - s0;
                }
                phase_b_item(j, c);
                n++;
                v = j.next_b.load(std::memory_order_acquire);
            }
        if ((uint32_t)(v >> 32) != my) g_stale++;
    }
    if (n) j.done_b.fetch_add(n, std::memory_order_release);
    ts.bar += spin;
    ts.b += __rdtsc() - t1 - spin; ts.bn += n;
}

// Reads the slot into the job (units = distinct experts with their users).
static void setup_job(Job& j, const CpuLayer& L, XSlot* s) {
    j.next_a = 1 << 29;  // a worker still in the last job's loops claims nothing while this is set up
    const uint32_t id = j.id.load(std::memory_order_relaxed) + 1;
    j.next_b.store((uint64_t)id << 32 | 0x7FFFFFFFu);
    j.slot = s;
    j.ntok = s->ntok;
    j.seq = s->seq_in;
    j.nu = 0;
    j.npk = 0;
    Unit hot0[MAXT * TOPK], hot1[MAXT * TOPK];
    int nh0 = 0, nh1 = 0;
    for (int t = 0; t < j.ntok; t++) {
        (s->xq_ok[t] ? g_tok_int : g_tok_flt)++;
        if (!s->xq_ok[t])  // the float kernel's input order (the integer kernel reads s->xq)
            for (int b = 0; b < LAT / 32; b++)
                for (int i = 0; i < 32; i++) j.xp[t][b * 32 + (i & 1) * 16 + (i >> 1)] = s->x[t][b * 32 + i];
        for (int i = 0; i < TOPK; i++) {
            if (!((s->cpumask[t] >> i) & 1)) continue;
            const int e = s->ids[t][i];
            const int hd = L.dev ? L.dev[e] : -1;
            const uint8_t* dn = L.dn ? L.dn[e] : L.experts + (size_t)e * EX_BYTES + EX_UP;
            Unit* list = hd < 0 ? j.u : (hd == 0 ? hot0 : hot1);
            int& n = hd < 0 ? j.nu : (hd == 0 ? nh0 : nh1);
            int k = 0;
            while (k < n && list[k].dn != dn) k++;
            if (k == n) {
                list[k].up = hd >= 0 ? nullptr : L.up ? L.up[e] : L.experts + (size_t)e * EX_BYTES;
                list[k].dn = dn;
                list[k].hot = hd;
                list[k].nuse = 0;
                n++;
            }
            list[k].use[list[k].nuse++] = {t, i};
        }
    }
    // Order: cold first (ready at t=0), then GPU-0 hot (ready ~20 us), then GPU-1 hot (PCIe x4, ready last).
    // Within each group, sort descending by nuse (LPT): heavy multi-token units first, lightest 1-use items last to cut B-wait.
    auto sort_lpt = [](Unit* a, int n) {
        for (int i = 1; i < n; i++) {
            Unit v = a[i]; int k = i;
            while (k > 0 && a[k - 1].nuse < v.nuse) { a[k] = a[k - 1]; k--; }
            a[k] = v;
        }
    };
    j.nfull = j.nu;
    sort_lpt(j.u, j.nfull);
    sort_lpt(hot0, nh0);
    sort_lpt(hot1, nh1);
    for (int k = 0; k < nh0; k++) j.u[j.nu++] = hot0[k];
    for (int k = 0; k < nh1; k++) j.u[j.nu++] = hot1[k];
    j.fuse_out = (L.dev != nullptr) ? 1 : 0;  // EX_HOT mode: all TOPK on CPU -> fuse weighted sum into slot->out[t]
    for (int k = 0; k < j.nu; k++) {
        j.udone[k].v.store(0, std::memory_order_relaxed);
        const int ng = unit_items(j, k);
        for (int m = 0; m < j.u[k].nuse; m++) {
            const Use us = j.u[k].use[m];
            j.pk[j.npk] = us;
            j.pku[j.npk++] = k;
            j.pk_ng[us.t][us.i] = ng;
        }
    }
    j.na = j.nfull * NGR + (j.nu - j.nfull) * NGD;
    j.nb = (j.fuse_out ? j.ntok : j.npk) * (LAT / OR);
    j.done_a = 0; j.done_b = 0;
    j.next_b.store((uint64_t)id << 32, std::memory_order_release);
    j.id.store(id, std::memory_order_release);  // after the counters: a worker that sees this id sees this job's barriers
    j.next_a.store(0, std::memory_order_release);
}

static void finish_job(const Job&, XSlot*) {}

static void init_tables() {
    for (int e = 0; e < 256; e++) SC[e] = e >= 2 ? bits_f((uint32_t)(e - 1) << 23) : bits_f(0x00200000u << e);
}

void cpu_compute_slot(const uint8_t* experts, XSlot* s, int quant) {
    init_tables();
    static Job* j = new Job;
    j->quant = quant;
    CpuLayer L;
    L.experts = experts;
    L.slot = s;
    setup_job(*j, L, s);
    run_phases(*j, 0);
    finish_job(*j, s);
}

// ---------------------------------------------------------------- service
static Job* g_job;
static std::atomic<unsigned> g_gen{0};
static std::atomic<bool> g_stop{false};
static std::atomic<bool> g_pause{false};
static std::atomic<int> g_mode{0};  // 0 = decode, 1 = prefill offload

// ---------------------------------------------------------------- hybrid prefill offload (low-pick cold experts on CPU)
struct PfCpuState {
    const PfCpuExp* exps = nullptr;
    int ne = 0, ntok = 0, quant = 1, nthreads = 1;
    const int* list = nullptr;
    const float* hlat = nullptr;
    float* out_z = nullptr;
    std::vector<XQ> xq;
    std::vector<uint8_t> xq_ok;
    std::vector<float> xp;  // [ntok * LAT] fallback when !quant or !xq_ok
    alignas(64) std::atomic<int> next_tok{0};
    alignas(64) std::atomic<int> prep_done{0};
    alignas(64) std::atomic<int> next_exp{0};
    alignas(64) std::atomic<int> work_done{0};
    alignas(64) std::atomic<int> ready{0};  // 1 while prefill job is active
};
static PfCpuState* g_pf = nullptr;

static bool make_xq_token(const float* x, XQ* xq) {
    for (int b = 0; b < LAT / 32; b++) {
        const float* xb = x + b * 32;
        float a = 0.f;
        for (int i = 0; i < 32; i++) { const float av = fabsf(xb[i]); if (av > a) a = av; }
        int eb = 0;
        if (a > 0.f) {
            const int e = (f_bits(a) >> 23) & 0xFF;
            eb = e - 127 - 17;
            if (e == 0 || e == 255 || eb < -125) return false;
        }
        const float scale_inv = bits_f((uint32_t)(127 - eb) << 23);
        const int p = b >> 1, half = b & 1;
        const float sf = bits_f((uint32_t)(126 + eb) << 23);
        for (int i = 0; i < 4; i++) xq->S[p][half * 4 + i] = sf;
        for (int g = 0; g < 4; g++) {
            int sum8 = 0;
            for (int j = 0; j < 8; j++) {
                const int lane = g * 8 + j;
                const float v = xb[lane] * scale_inv;
                const int xi = (int)v;
                if ((float)xi != v) return false;
                sum8 += xi;
                const int pos = half * 16 + (lane >> 1);
                int8_t* d = (lane & 1) ? xq->O[p][0] : xq->E[p][0];
                d[pos] = (int8_t)(xi & 127);
                d[32 + pos] = (int8_t)((xi >> 7) & 127);
                d[64 + pos] = (int8_t)(xi >> 14);
            }
            xq->C[p][half * 4 + g] = 12 * sum8;
        }
    }
    return true;
}

// Pre-decode 4 rows of w1 (384 B x 4) once into 3 KB L1 buffer, then compute up4_vnni for all kn tokens (bit-identical to up4_vnni).
static inline void up4_vnni_batch(const uint8_t* w, const uint8_t* sg, const XQ* xqs, const int* toks, int kn, float (*h_all)[32], int r_off) {
    const __m256i LUT = _mm256_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
                                         12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0);
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    alignas(32) uint8_t dec_lo[LAT / 64][4][32], dec_hi[LAT / 64][4][32];
    alignas(32) float sw_arr[LAT / 64][8];
    for (int p = 0; p < LAT / 64; p++) {
        for (int r = 0; r < 4; r++) {
            const __m256i v = _mm256_loadu_si256((const __m256i*)(w + r * (LAT / 2) + p * 32));
            _mm256_store_si256((__m256i*)dec_lo[p][r], _mm256_shuffle_epi8(LUT, _mm256_and_si256(v, m4)));
            _mm256_store_si256((__m256i*)dec_hi[p][r], _mm256_shuffle_epi8(LUT, _mm256_and_si256(_mm256_srli_epi16(v, 4), m4)));
        }
        const __m256 sw = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(sg + p * 8))), 23));
        _mm256_store_ps(sw_arr[p], sw);
    }
    for (int k = 0; k < kn; k++) {
        const XQ& q = xqs[toks[k]];
        __m256 facc = _mm256_setzero_ps();
        for (int p = 0; p < LAT / 64; p++) {
            __m256i I[4];
            const __m256i E0 = _mm256_load_si256((const __m256i*)q.E[p][0]), E1 = _mm256_load_si256((const __m256i*)q.E[p][1]),
                          E2 = _mm256_load_si256((const __m256i*)q.E[p][2]);
            const __m256i O0 = _mm256_load_si256((const __m256i*)q.O[p][0]), O1 = _mm256_load_si256((const __m256i*)q.O[p][1]),
                          O2 = _mm256_load_si256((const __m256i*)q.O[p][2]);
            const __m256i C = _mm256_load_si256((const __m256i*)q.C[p]);
            for (int r = 0; r < 4; r++) {
                const __m256i lo = _mm256_load_si256((const __m256i*)dec_lo[p][r]);
                const __m256i hi = _mm256_load_si256((const __m256i*)dec_hi[p][r]);
                __m256i a0 = dpbusd_epi32(_mm256_setzero_si256(), lo, E0);
                __m256i a1 = dpbusd_epi32(_mm256_setzero_si256(), lo, E1);
                __m256i a2 = dpbusd_epi32(_mm256_setzero_si256(), lo, E2);
                a0 = dpbusd_epi32(a0, hi, O0);
                a1 = dpbusd_epi32(a1, hi, O1);
                a2 = dpbusd_epi32(a2, hi, O2);
                __m256i t = _mm256_add_epi32(_mm256_slli_epi32(a2, 7), a1);
                t = _mm256_add_epi32(_mm256_slli_epi32(t, 7), a0);
                I[r] = _mm256_sub_epi32(t, C);
            }
            const __m256i hh = _mm256_hadd_epi32(_mm256_hadd_epi32(I[0], I[1]), _mm256_hadd_epi32(I[2], I[3]));
            facc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(hh), _mm256_mul_ps(_mm256_load_ps(sw_arr[p]), _mm256_load_ps(q.S[p])), facc);
        }
        _mm_storeu_ps(h_all[k] + r_off, _mm_add_ps(_mm256_castps256_ps128(facc), _mm256_extractf128_ps(facc, 1)));
    }
}

static void run_prefill_worker(PfCpuState& pf) {
    // Phase 1: convert tokens' latents to XQ (quant) or permuted xp (float fallback) across all threads
    for (int t0; (t0 = pf.next_tok.fetch_add(16, std::memory_order_relaxed)) < pf.ntok;) {
        const int t1 = t0 + 16 < pf.ntok ? t0 + 16 : pf.ntok;
        for (int t = t0; t < t1; t++) {
            const float* x = pf.hlat + (size_t)t * LAT;
            bool ok = pf.quant && make_xq_token(x, &pf.xq[t]);
            pf.xq_ok[t] = ok ? 1 : 0;
            if (!ok) {
                float* xp = pf.xp.data() + (size_t)t * LAT;
                for (int b = 0; b < LAT / 32; b++)
                    for (int i = 0; i < 32; i++) xp[b * 32 + (i & 1) * 16 + (i >> 1)] = x[b * 32 + i];
            }
        }
    }
    if (pf.prep_done.fetch_add(1, std::memory_order_acq_rel) + 1 < pf.nthreads) {
        while (pf.prep_done.load(std::memory_order_acquire) < pf.nthreads) _mm_pause();
    }
    // Phase 2: dynamic per-expert work (outer loop over rb keeps 12 KB of w1 in L1 across all picks of the expert!)
    constexpr int MAX_K = 64;
    for (int ei; (ei = pf.next_exp.fetch_add(1, std::memory_order_relaxed)) < pf.ne;) {
        const PfCpuExp& ex = pf.exps[ei];
        const uint8_t* q = ex.up;
        const uint8_t* s = q + EX_W1;
        const uint8_t* dn = ex.dn;
        const int np = ex.n;
        for (int p0 = 0; p0 < np; p0 += MAX_K) {
            const int kn = np - p0 < MAX_K ? np - p0 : MAX_K;
            int toks[MAX_K];
            float* outs[MAX_K];
            bool any[MAX_K];
            bool all_xq = true;
            for (int k = 0; k < kn; k++) {
                toks[k] = pf.list[ex.start + p0 + k] / TOPK;
                outs[k] = pf.out_z + (size_t)(ex.out_off + p0 + k) * LAT;
                any[k] = false;
                if (!pf.xq_ok[toks[k]]) all_xq = false;
            }
            for (int rb = 0; rb < RB; rb++) {
                const uint8_t* qb = q + (size_t)rb * 32 * (LAT / 2);
                const uint8_t* sb = s + (size_t)(rb * 8) * (LAT / 32) * 4;
                alignas(32) float h_all[MAX_K][32];
                alignas(32) float hq[MAX_K][32];
                uint32_t mk[MAX_K];
                uint32_t umask = 0;
                if (all_xq && kn >= 2) {
                    for (int r = 0; r < 32; r += 4)
                        up4_vnni_batch(qb + (size_t)r * (LAT / 2), sb + (size_t)(r >> 2) * (LAT / 32) * 4,
                                       pf.xq.data(), toks, kn, h_all, r);
                    for (int k = 0; k < kn; k++) {
                        act_requant32(h_all[k], hq[k], pf.quant);
                        uint32_t m = 0;
                        for (int r = 0; r < 32; r++) m |= (uint32_t)(hq[k][r] != 0.f) << r;
                        mk[k] = m;
                        umask |= m;
                    }
                } else {
                    for (int k = 0; k < kn; k++) {
                        const int t = toks[k];
                        alignas(16) float h[32];
                        if (pf.xq_ok[t]) {
                            const XQ& xq = pf.xq[t];
                            for (int r = 0; r < 32; r += 4)
                                up4_vnni(qb + (size_t)r * (LAT / 2), sb + (size_t)(r >> 2) * (LAT / 32) * 4, xq, h + r);
                        } else {
                            const float* xp = pf.xp.data() + (size_t)t * LAT;
                            for (int r = 0; r < 32; r++)
                                h[r] = row_dot768(qb + (size_t)r * (LAT / 2), sb + (size_t)(r >> 2) * (LAT / 32) * 4 + (r & 3), xp);
                        }
                        act_requant32(h, hq[k], pf.quant);
                        uint32_t m = 0;
                        for (int r = 0; r < 32; r++) m |= (uint32_t)(hq[k][r] != 0.f) << r;
                        mk[k] = m;
                        umask |= m;
                    }
                }
                if (umask) {
                    prefetch_down(dn, rb, umask);
                    for (int k = 0; k < kn; k++)
                        if (mk[k]) { down_block(dn, rb, hq[k], mk[k], outs[k], any[k]); any[k] = true; }
                }
            }
            for (int k = 0; k < kn; k++)
                if (!any[k]) memset(outs[k], 0, LAT * sizeof(float));
        }
    }
    pf.work_done.fetch_add(1, std::memory_order_release);
}
static std::vector<std::thread> g_threads;
static std::vector<CpuLayer> g_layers;
static std::atomic<long long> g_jobs{0}, g_busy_ns{0}, g_idle_ns{0}, g_pa_ns{0}, g_pb_ns{0}, g_fin_ns{0};
static long long qpc_ns() {
#ifdef _WIN32
    LARGE_INTEGER c, f; QueryPerformanceCounter(&c); QueryPerformanceFrequency(&f);
    return (long long)(c.QuadPart * (1e9 / f.QuadPart));
#else
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long long)ts.tv_sec * 1000000000LL + ts.tv_nsec;
#endif
}
static inline void os_sleep_ms(int ms) {
#ifdef _WIN32
    Sleep(ms);
#else
    usleep((useconds_t)ms * 1000u);
#endif
}
static inline void os_yield() {
#ifdef _WIN32
    Sleep(0);
#else
    sched_yield();
#endif
}
void cpu_stats(int* jobs, double* busy_us, double* idle_us, int reset) {
    const long long j = g_jobs.load();
    *jobs = (int)j;
    *busy_us = j ? g_busy_ns.load() / 1e3 / j : 0;
    *idle_us = j ? g_idle_ns.load() / 1e3 / j : 0;
    if (g_check_int)
        fprintf(stderr, "  integer kernel check: %lld rows, %lld with relative difference > 1e-4, worst %.3g\n", g_chk_rows.load(),
                g_chk_bad.load(), bits_f((uint32_t)g_chk_worst.load()));
    if (j) fprintf(stderr, "  CPU phases per job: setup+A %.0f us, B %.0f us, finish %.0f us; stale-worker guard fired %lld times; tokens via integer kernel %lld, float %lld\n",
                   g_pa_ns.load() / 1e3 / j, g_pb_ns.load() / 1e3 / j, g_fin_ns.load() / 1e3 / j, g_stale.load(), g_tok_int.load(), g_tok_flt.load());
    unsigned long long dn_nz = 0, dn_rows = 0;
    for (int c = 0; c < 20; c++) { dn_nz += g_ts[c].dn_nz; dn_rows += g_ts[c].dn_rows; }
    if (dn_rows) fprintf(stderr, "  hot experts' down projections: %.1f%% of activations nonzero\n", 100.0 * dn_nz / dn_rows);
    if (j) {
        // TSC rate
        const long long t0 = qpc_ns();
        const unsigned long long r0 = __rdtsc();
        os_sleep_ms(20);
        const long long t1 = qpc_ns();
        const double tpu = (__rdtsc() - r0) / std::max(1.0, (t1 - t0) / 1e3);  // ticks per us
        fprintf(stderr, "  per thread (us per job): cpu  wake  A(items) [up act down hq-wait]  B-wait  B(items)\n");
        for (int c = 0; c < 20; c++) {
            const TStat& t = g_ts[c];
            if (!t.jobs) continue;
            const double n = (double)t.jobs;
            fprintf(stderr, "    %2d %5.1f %6.1f(%4.1f) [%5.1f %5.1f %5.1f %5.1f] %6.1f %6.1f(%4.1f)\n", c, t.wake / tpu / n,
                    t.a / tpu / n, t.an / n, t.up / tpu / n, t.act / tpu / n, t.dn / tpu / n, t.wt / tpu / n, t.bar / tpu / n,
                    t.b / tpu / n, t.bn / n);
        }
    }
    if (reset) { g_jobs = 0; g_busy_ns = 0; g_idle_ns = 0; g_pa_ns = 0; g_pb_ns = 0; g_fin_ns = 0; memset(g_ts, 0, sizeof g_ts); }
}

#ifndef _WIN32
static constexpr int THREAD_PRIORITY_HIGHEST = 0;
static constexpr int THREAD_PRIORITY_TIME_CRITICAL = 0;
#endif

static void pin(int cpu, int prio) {
#ifdef _WIN32
    SetThreadAffinityMask(GetCurrentThread(), 1ull << cpu);
    SetThreadPriority(GetCurrentThread(), prio);
#else
    (void)prio;
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu > 0 && cpu >= 0 && cpu < ncpu) {
        cpu_set_t cs;
        CPU_ZERO(&cs);
        CPU_SET(cpu, &cs);
        pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
    }
#endif
    _mm_setcsr(_mm_getcsr() | 0x8040);  // FTZ + DAZ (subnormal intermediates do not occur in sums that matter)
}

// Hot-spin budget (~15-20 ms on modern x86) so consecutive MoE layers and decode steps wake with
// zero latency, while idle periods (startup, between HTTP requests) drop to ~0% CPU instead of
// starving the host OS and control plane with 14 high-priority spin loops.
static constexpr int IDLE_SPINS = (1 << 19);

static void worker(int cpu) {
    pin(cpu, THREAD_PRIORITY_HIGHEST);
    unsigned last = 0;
    int spins = IDLE_SPINS;  // start asleep until the first job arrives
    for (;;) {
        unsigned g;
        while ((g = g_gen.load(std::memory_order_acquire)) == last) {
            if (g_stop.load(std::memory_order_relaxed)) return;
            if (g_pause.load(std::memory_order_relaxed) || spins >= IDLE_SPINS) {
                os_sleep_ms(1);
                continue;
            }
            _mm_pause();
            ++spins;
        }
        last = g;
        spins = 0;
        if (g_mode.load(std::memory_order_acquire) == 1) run_prefill_worker(*g_pf);
        else run_phases(*g_job, cpu);
    }
}

static void master(int cpu) {
    pin(cpu, THREAD_PRIORITY_HIGHEST);
    Job& j = *g_job;
    size_t li = 0;
    long long t_end = qpc_ns();
    int spins = IDLE_SPINS;  // start asleep until the first request arrives
    while (!g_stop.load(std::memory_order_relaxed)) {
        const CpuLayer& L = g_layers[li];
        XSlot* s = L.slot;
        uint32_t seq;
        while ((seq = s->seq_in) == s->seq_out) {
            if (g_stop.load(std::memory_order_relaxed)) return;
            if (g_pf && g_pf->ready.load(std::memory_order_acquire)) {
                g_mode.store(1, std::memory_order_release);
                g_gen.fetch_add(1, std::memory_order_release);
                run_prefill_worker(*g_pf);
                while (g_pf->work_done.load(std::memory_order_acquire) < g_pf->nthreads) _mm_pause();
                g_mode.store(0, std::memory_order_release);
                g_pf->ready.store(0, std::memory_order_release);
                spins = 0;
                continue;
            }
            if (g_pause.load(std::memory_order_relaxed) || spins >= IDLE_SPINS) {
                os_sleep_ms(1);
                continue;
            }
            _mm_pause();
            ++spins;
        }
        spins = 0;
        std::atomic_thread_fence(std::memory_order_acquire);
        const long long t_start = qpc_ns();
        if (t_start - t_end < 5000000) g_idle_ns += t_start - t_end;  // gaps over 5 ms = between generations
        setup_job(j, L, s);
        g_gen_tsc.store(__rdtsc(), std::memory_order_relaxed);
        g_gen.fetch_add(1, std::memory_order_release);
        run_phases(j, cpu);
        const long long ta = qpc_ns();
        while (j.done_b.load(std::memory_order_acquire) < j.nb) _mm_pause();
        const long long tb = qpc_ns();
        finish_job(j, s);
        g_fin_ns += qpc_ns() - tb;
        g_pb_ns += tb - ta;
        g_pa_ns += ta - t_start;
        std::atomic_thread_fence(std::memory_order_release);
        s->seq_out = seq;
        t_end = qpc_ns();
        g_busy_ns += t_end - t_start;
        g_jobs++;
        li = (li + 1) % g_layers.size();
    }
}

void cpu_start(const CpuLayer* layers, int nlayers, int threads, int quant) {
    init_tables();
    if (nlayers <= 0) return;
    g_layers.assign(layers, layers + nlayers);
    g_job = new Job;
    g_job->quant = quant;
    g_pf = new PfCpuState;
    g_stop = false;
    // i5-13500: logical 0-11 = 6 P-cores x 2 hyperthreads, 12-19 = E-cores. Master on P-core 0, workers on the other
    // P-cores' first threads, then the E-cores, then the hyperthreads (measured: 14 threads without HT is best).
    // On other CPU topologies, assign logical CPUs 1..min(threads-1, ncpu-1) (g_ts holds up to 20 slots).
    const int ncpu = std::max(1, (int)std::thread::hardware_concurrency());
    static const int hybrid20[] = {2, 4, 6, 8, 10, 12, 13, 14, 15, 16, 17, 18, 19, 3, 5, 7, 9, 11, 1};
    std::vector<int> order;
    if (ncpu == 20) {
        order.assign(hybrid20, hybrid20 + 19);
    } else {
        for (int c = 1; c < std::min(ncpu, 20); ++c) order.push_back(c);
    }
    const int nw = std::max(0, std::min(threads - 1, (int)order.size()));
    g_pf->nthreads = nw + 1;
    for (int i = 0; i < nw; i++) g_threads.emplace_back(worker, order[i]);
    g_threads.emplace_back(master, 0);
}

void cpu_prefill_start(const PfCpuExp* exps, int ne, const int* list, const float* hlat, int ntok, float* out_z, int quant) {
    if (ne <= 0) return;
    if (!g_pf) { g_pf = new PfCpuState; g_pf->nthreads = 1; }
    PfCpuState& pf = *g_pf;
    if ((int)pf.xq.size() < ntok) {
        pf.xq.resize(ntok);
        pf.xq_ok.resize(ntok);
        pf.xp.resize((size_t)ntok * LAT);
    }
    pf.exps = exps; pf.ne = ne; pf.ntok = ntok; pf.quant = quant;
    pf.list = list; pf.hlat = hlat; pf.out_z = out_z;
    pf.next_tok.store(0, std::memory_order_relaxed);
    pf.prep_done.store(0, std::memory_order_relaxed);
    pf.next_exp.store(0, std::memory_order_relaxed);
    pf.work_done.store(0, std::memory_order_relaxed);
    if (g_threads.empty()) {
        run_prefill_worker(pf);
        return;
    }
    pf.ready.store(1, std::memory_order_release);
}

void cpu_prefill_wait() {
    if (!g_pf) return;
    while (g_pf->ready.load(std::memory_order_acquire)) _mm_pause();
}

void cpu_pause(bool on) { g_pause.store(on, std::memory_order_release); }

void cpu_stop() {
    g_pause.store(false, std::memory_order_release);
    g_stop = true;
    for (auto& t : g_threads) t.join();
    g_threads.clear();
}

}  // namespace m5
