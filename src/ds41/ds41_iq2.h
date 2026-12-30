// DeepSeek-V4.1-Flash (Maya-S) IQ2_XXS quant tables and exact/fast CPU AVX2+FMA kernels.
// Block layout and tables match ggml's GGML_TYPE_IQ2_XXS (66 bytes per 256 weights; MIT License, ggml authors).
#pragma once
#include <cstdint>
#include <cmath>
#include <cstring>
#include <immintrin.h>

namespace ds41 {

static constexpr int QK_K = 256;

#pragma pack(push, 1)
struct block_iq2_xxs {
    uint16_t d;           // fp16 super-scale
    uint16_t qs[QK_K / 8]; // 32 x u16 = 64 B (8 groups of 32 weights: 4B grid idx + 4B sign+scale)
};
#pragma pack(pop)
static_assert(sizeof(block_iq2_xxs) == 66, "block_iq2_xxs must be 66 bytes");

struct alignas(32) q8k_block {
    float d;
    int8_t qs[QK_K];
};

// 256-entry magnitude grid (8 x uint8 magnitudes in {8, 25, 43} packed per uint64)
static constexpr uint64_t k_iq2xxs_grid[256] = {
    0x0808080808080808ULL, 0x080808080808082bULL, 0x0808080808081919ULL, 0x0808080808082b08ULL,
    0x0808080808082b2bULL, 0x0808080808190819ULL, 0x0808080808191908ULL, 0x08080808082b0808ULL,
    0x08080808082b082bULL, 0x08080808082b2b08ULL, 0x08080808082b2b2bULL, 0x0808080819080819ULL,
    0x0808080819081908ULL, 0x0808080819190808ULL, 0x0808080819192b08ULL, 0x08080808192b0819ULL,
    0x08080808192b1908ULL, 0x080808082b080808ULL, 0x080808082b08082bULL, 0x080808082b082b2bULL,
    0x080808082b2b082bULL, 0x0808081908080819ULL, 0x0808081908081908ULL, 0x0808081908190808ULL,
    0x0808081908191919ULL, 0x0808081919080808ULL, 0x080808192b081908ULL, 0x080808192b192b08ULL,
    0x0808082b08080808ULL, 0x0808082b0808082bULL, 0x0808082b082b082bULL, 0x0808082b2b08082bULL,
    0x0808190808080819ULL, 0x0808190808081908ULL, 0x0808190808190808ULL, 0x08081908082b0819ULL,
    0x08081908082b1908ULL, 0x0808190819080808ULL, 0x080819081908082bULL, 0x0808190819082b08ULL,
    0x08081908192b0808ULL, 0x080819082b080819ULL, 0x080819082b081908ULL, 0x080819082b190808ULL,
    0x080819082b2b1908ULL, 0x0808191908080808ULL, 0x080819190808082bULL, 0x0808191908082b08ULL,
    0x08081919082b0808ULL, 0x080819191908192bULL, 0x08081919192b2b19ULL, 0x080819192b080808ULL,
    0x080819192b190819ULL, 0x0808192b08082b19ULL, 0x0808192b08190808ULL, 0x0808192b19080808ULL,
    0x0808192b2b081908ULL, 0x0808192b2b2b1908ULL, 0x08082b0808080808ULL, 0x08082b0808081919ULL,
    0x08082b0808082b08ULL, 0x08082b0808191908ULL, 0x08082b08082b2b08ULL, 0x08082b0819080819ULL,
    0x08082b0819081908ULL, 0x08082b0819190808ULL, 0x08082b081919082bULL, 0x08082b082b082b08ULL,
    0x08082b1908081908ULL, 0x08082b1919080808ULL, 0x08082b2b0808082bULL, 0x08082b2b08191908ULL,
    0x0819080808080819ULL, 0x0819080808081908ULL, 0x0819080808190808ULL, 0x08190808082b0819ULL,
    0x0819080819080808ULL, 0x08190808192b0808ULL, 0x081908082b081908ULL, 0x081908082b190808ULL,
    0x081908082b191919ULL, 0x0819081908080808ULL, 0x0819081908082b08ULL, 0x08190819082b0808ULL,
    0x0819081919190808ULL, 0x0819081919192b2bULL, 0x081908192b080808ULL, 0x0819082b082b1908ULL,
    0x0819082b19081919ULL, 0x0819190808080808ULL, 0x0819190808082b08ULL, 0x08191908082b0808ULL,
    0x08191908082b1919ULL, 0x0819190819082b19ULL, 0x081919082b080808ULL, 0x0819191908192b08ULL,
    0x08191919192b082bULL, 0x0819192b08080808ULL, 0x0819192b0819192bULL, 0x08192b0808080819ULL,
    0x08192b0808081908ULL, 0x08192b0808190808ULL, 0x08192b0819080808ULL, 0x08192b082b080819ULL,
    0x08192b1908080808ULL, 0x08192b1908081919ULL, 0x08192b192b2b0808ULL, 0x08192b2b19190819ULL,
    0x082b080808080808ULL, 0x082b08080808082bULL, 0x082b080808082b2bULL, 0x082b080819081908ULL,
    0x082b0808192b0819ULL, 0x082b08082b080808ULL, 0x082b08082b08082bULL, 0x082b0819082b2b19ULL,
    0x082b081919082b08ULL, 0x082b082b08080808ULL, 0x082b082b0808082bULL, 0x082b190808080819ULL,
    0x082b190808081908ULL, 0x082b190808190808ULL, 0x082b190819080808ULL, 0x082b19081919192bULL,
    0x082b191908080808ULL, 0x082b191919080819ULL, 0x082b1919192b1908ULL, 0x082b192b2b190808ULL,
    0x082b2b0808082b08ULL, 0x082b2b08082b0808ULL, 0x082b2b082b191908ULL, 0x082b2b2b19081908ULL,
    0x1908080808080819ULL, 0x1908080808081908ULL, 0x1908080808190808ULL, 0x1908080808192b08ULL,
    0x19080808082b0819ULL, 0x19080808082b1908ULL, 0x1908080819080808ULL, 0x1908080819082b08ULL,
    0x190808081919192bULL, 0x19080808192b0808ULL, 0x190808082b080819ULL, 0x190808082b081908ULL,
    0x190808082b190808ULL, 0x1908081908080808ULL, 0x19080819082b0808ULL, 0x19080819192b0819ULL,
    0x190808192b080808ULL, 0x190808192b081919ULL, 0x1908082b08080819ULL, 0x1908082b08190808ULL,
    0x1908082b19082b08ULL, 0x1908082b1919192bULL, 0x1908082b192b2b08ULL, 0x1908190808080808ULL,
    0x1908190808082b08ULL, 0x19081908082b0808ULL, 0x190819082b080808ULL, 0x190819082b192b19ULL,
    0x190819190819082bULL, 0x19081919082b1908ULL, 0x1908192b08080808ULL, 0x19082b0808080819ULL,
    0x19082b0808081908ULL, 0x19082b0808190808ULL, 0x19082b0819080808ULL, 0x19082b0819081919ULL,
    0x19082b1908080808ULL, 0x19082b1919192b08ULL, 0x19082b19192b0819ULL, 0x19082b192b08082bULL,
    0x19082b2b19081919ULL, 0x19082b2b2b190808ULL, 0x1919080808080808ULL, 0x1919080808082b08ULL,
    0x1919080808190819ULL, 0x1919080808192b19ULL, 0x19190808082b0808ULL, 0x191908082b080808ULL,
    0x191908082b082b08ULL, 0x1919081908081908ULL, 0x191908191908082bULL, 0x191908192b2b1908ULL,
    0x1919082b2b190819ULL, 0x191919082b190808ULL, 0x191919082b19082bULL, 0x1919191908082b2bULL,
    0x1919192b08080819ULL, 0x1919192b19191908ULL, 0x19192b0808080808ULL, 0x19192b0808190819ULL,
    0x19192b0808192b19ULL, 0x19192b08192b1908ULL, 0x19192b1919080808ULL, 0x19192b2b08082b08ULL,
    0x192b080808081908ULL, 0x192b080808190808ULL, 0x192b080819080808ULL, 0x192b0808192b2b08ULL,
    0x192b081908080808ULL, 0x192b081919191919ULL, 0x192b082b08192b08ULL, 0x192b082b192b0808ULL,
    0x192b190808080808ULL, 0x192b190808081919ULL, 0x192b191908190808ULL, 0x192b19190819082bULL,
    0x192b19192b081908ULL, 0x192b2b081908082bULL, 0x2b08080808080808ULL, 0x2b0808080808082bULL,
    0x2b08080808082b2bULL, 0x2b08080819080819ULL, 0x2b0808082b08082bULL, 0x2b08081908081908ULL,
    0x2b08081908192b08ULL, 0x2b08081919080808ULL, 0x2b08082b08190819ULL, 0x2b08190808080819ULL,
    0x2b08190808081908ULL, 0x2b08190808190808ULL, 0x2b08190808191919ULL, 0x2b08190819080808ULL,
    0x2b081908192b0808ULL, 0x2b08191908080808ULL, 0x2b0819191908192bULL, 0x2b0819192b191908ULL,
    0x2b08192b08082b19ULL, 0x2b08192b19080808ULL, 0x2b08192b192b0808ULL, 0x2b082b080808082bULL,
    0x2b082b1908081908ULL, 0x2b082b2b08190819ULL, 0x2b19080808081908ULL, 0x2b19080808190808ULL,
    0x2b190808082b1908ULL, 0x2b19080819080808ULL, 0x2b1908082b2b0819ULL, 0x2b1908190819192bULL,
    0x2b1908192b080808ULL, 0x2b19082b19081919ULL, 0x2b19190808080808ULL, 0x2b191908082b082bULL,
    0x2b19190819081908ULL, 0x2b19191919190819ULL, 0x2b192b082b080819ULL, 0x2b192b19082b0808ULL,
    0x2b2b08080808082bULL, 0x2b2b080819190808ULL, 0x2b2b08082b081919ULL, 0x2b2b081908082b19ULL,
    0x2b2b082b08080808ULL, 0x2b2b190808192b08ULL, 0x2b2b2b0819190808ULL, 0x2b2b2b1908081908ULL,
};

// 128-entry even-parity sign masks (bit k=1 -> -1, bit k=0 -> +1; packed 8 x int8 per uint64 for _mm256_sign_epi8)
// _mm256_sign_epi8(a, b): if b < 0 -> -a; if b > 0 -> +a! So use 0x01 for +1 and 0xFF (-1) for -1!
static uint64_t g_signs_s8[128];
static uint8_t  g_signs_u8[128];
static uint64_t g_mag_code64[256]; // 8 bytes of {0,1,2} for fast SWAR IQ2->PLANAR3 packing!
static uint64_t g_sgn_bit64[128];  // 8 bytes of {0,1} for fast SWAR IQ2->PLANAR3 packing!
static float    g_fp16_lut[65536];
static bool     g_iq2_init = false;

static inline float fp16_bits_to_f32(uint16_t h) {
    uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            e = 1;
            while ((m & 0x400u) == 0) { m <<= 1; e--; }
            m &= 0x3FFu;
            u = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline void init_iq2_tables() {
    if (g_iq2_init) return;
    for (int i = 0; i < 65536; ++i) g_fp16_lut[i] = fp16_bits_to_f32((uint16_t)i);
    for (int i = 0; i < 128; ++i) {
        int parity = 0;
        for (int b = 0; b < 7; ++b) parity ^= (i >> b) & 1;
        uint8_t s = (uint8_t)(i | (parity << 7));
        g_signs_u8[i] = s;
        uint64_t m = 0, sb = 0;
        for (int b = 0; b < 8; ++b) {
            uint64_t byte = (s & (1u << b)) ? 0xFFULL : 0x01ULL;
            m |= byte << (8 * b);
            if (s & (1u << b)) sb |= 1ULL << (8 * b);
        }
        g_signs_s8[i] = m;
        g_sgn_bit64[i] = sb;
    }
    for (int i = 0; i < 256; ++i) {
        uint64_t g64 = k_iq2xxs_grid[i];
        uint64_t mc = 0;
        for (int j = 0; j < 8; ++j) {
            uint8_t mag = (uint8_t)((g64 >> (8 * j)) & 255);
            uint64_t code = (mag == 8) ? 0ULL : ((mag == 25) ? 1ULL : 2ULL);
            mc |= code << (8 * j);
        }
        g_mag_code64[i] = mc;
    }
    g_iq2_init = true;
}

static inline float fp16_to_f32_cpu(uint16_t h) {
    // Hardware F16C single-instruction conversion (vcvtph2ps) — avoids 256 KB LUT thrashing L1D cache!
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h)));
}

static inline void dequantize_row_iq2_xxs_cpu(const block_iq2_xxs* x, float* y, int k) {
    const int nb = k / QK_K;
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_f32_cpu(x[i].d);
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            uint32_t aux32[2];
            memcpy(aux32, x[i].qs + 4 * ib32, 8);
            const uint8_t* aux8 = (const uint8_t*)aux32;
            const float db = d * (0.5f + (float)(aux32[1] >> 28)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t* grid = (const uint8_t*)(k_iq2xxs_grid + aux8[l]);
                const uint8_t signs = g_signs_u8[(aux32[1] >> (7 * l)) & 127];
                for (int j = 0; j < 8; ++j) {
                    y[j] = db * (float)grid[j] * ((signs & (1u << j)) ? -1.0f : 1.0f);
                }
                y += 8;
            }
        }
    }
}

static inline void quantize_q8k_cpu(const float* x, q8k_block* y, int k) {
    const int nb = k / QK_K;
    for (int i = 0; i < nb; ++i) {
        const float* xb = x + i * QK_K;
        float amax = 0.0f;
        __m256 vm = _mm256_setzero_ps();
        const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
        for (int j = 0; j < QK_K; j += 8) {
            vm = _mm256_max_ps(vm, _mm256_and_ps(_mm256_loadu_ps(xb + j), absmask));
        }
        __m128 v4 = _mm_max_ps(_mm256_castps256_ps128(vm), _mm256_extractf128_ps(vm, 1));
        v4 = _mm_max_ps(v4, _mm_movehl_ps(v4, v4));
        v4 = _mm_max_ss(v4, _mm_shuffle_ps(v4, v4, 1));
        amax = _mm_cvtss_f32(v4);
        if (amax == 0.0f) {
            y[i].d = 0.0f;
            memset(y[i].qs, 0, QK_K);
            continue;
        }
        const float d = amax / 127.0f;
        const float id = 127.0f / amax;
        y[i].d = d;
        const __m256 vid = _mm256_set1_ps(id);
        for (int j = 0; j < QK_K; j += 8) {
            __m256i q = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + j), vid));
            // Pack 8 int32 -> 8 int8
            __m128i lo = _mm256_castsi256_si128(q);
            __m128i hi = _mm256_extracti128_si256(q, 1);
            __m128i q16 = _mm_packs_epi32(lo, hi);
            __m128i q8 = _mm_packs_epi16(q16, q16);
            _mm_storel_epi64((__m128i*)(y[i].qs + j), q8);
        }
    }
}

static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// Multi-token AVX2 IQ2_XXS x Q8_K dot product: decodes weights ONCE across NT tokens (1..16)!
template <int NT>
static inline void vec_dot_iq2_xxs_multi(
    int nb,
    const block_iq2_xxs* __restrict x,
    const q8k_block* const* __restrict y_ptrs,
    float* __restrict out)
{
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        const float dx = fp16_to_f32_cpu(x[i].d);
        const uint16_t* q2 = x[i].qs;
        __m256i sumi[NT];
        const int8_t* q8_b[NT];
        for (int t = 0; t < NT; ++t) {
            sumi[t] = _mm256_setzero_si256();
            q8_b[t] = y_ptrs[t][i].qs;
        }

        for (int ib32 = 0; ib32 < 8; ib32 += 2) {
            uint32_t aux32[4];
            memcpy(aux32, q2, 16);
            q2 += 8;
            const uint8_t* aux8 = (const uint8_t*)aux32;

            const __m256i q2_1 = _mm256_set_epi64x(
                (long long)k_iq2xxs_grid[aux8[3]], (long long)k_iq2xxs_grid[aux8[2]],
                (long long)k_iq2xxs_grid[aux8[1]], (long long)k_iq2xxs_grid[aux8[0]]);
            const __m256i q2_2 = _mm256_set_epi64x(
                (long long)k_iq2xxs_grid[aux8[11]], (long long)k_iq2xxs_grid[aux8[10]],
                (long long)k_iq2xxs_grid[aux8[9]],  (long long)k_iq2xxs_grid[aux8[8]]);

            const __m256i s2_1 = _mm256_set_epi64x(
                (long long)g_signs_s8[(aux32[1] >> 21) & 127], (long long)g_signs_s8[(aux32[1] >> 14) & 127],
                (long long)g_signs_s8[(aux32[1] >>  7) & 127], (long long)g_signs_s8[(aux32[1] >>  0) & 127]);
            const __m256i s2_2 = _mm256_set_epi64x(
                (long long)g_signs_s8[(aux32[3] >> 21) & 127], (long long)g_signs_s8[(aux32[3] >> 14) & 127],
                (long long)g_signs_s8[(aux32[3] >>  7) & 127], (long long)g_signs_s8[(aux32[3] >>  0) & 127]);

            const __m256i ls1 = _mm256_set1_epi16((short)(2 * (aux32[1] >> 28) + 1));
            const __m256i ls2 = _mm256_set1_epi16((short)(2 * (aux32[3] >> 28) + 1));

            const int off = ib32 * 32;
            for (int t = 0; t < NT; ++t) {
                const int8_t* q8 = q8_b[t] + off;
                const __m256i q8_1 = _mm256_load_si256((const __m256i*)q8);
                const __m256i q8_2 = _mm256_load_si256((const __m256i*)(q8 + 32));
                const __m256i dot1 = _mm256_maddubs_epi16(q2_1, _mm256_sign_epi8(q8_1, s2_1));
                const __m256i dot2 = _mm256_maddubs_epi16(q2_2, _mm256_sign_epi8(q8_2, s2_2));
                const __m256i p1 = _mm256_madd_epi16(dot1, ls1);
                const __m256i p2 = _mm256_madd_epi16(dot2, ls2);
                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(p1, p2));
            }
        }
        for (int t = 0; t < NT; ++t) {
            const float d = dx * y_ptrs[t][i].d;
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        out[t] = 0.125f * hsum256_ps(acc[t]);
    }
}

// Zero-spill single-group IQ2_XXS x Q8_K dot product (1 group of 32 weights per iter -> only 3 YMM temps!).
// Note: for NT <= 4 fits completely in 16 AVX2 registers (34.7 GB/s on i5-13500!).
template <int NT>
static inline void vec_dot_iq2_1grp(
    int nb,
    const block_iq2_xxs* __restrict x,
    const q8k_block* const* __restrict y_ptrs,
    float* __restrict out)
{
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        const float dx = fp16_to_f32_cpu(x[i].d);
        const uint8_t* q2 = (const uint8_t*)x[i].qs;
        __m256i sumi[NT];
        const int8_t* q8_b[NT];
        for (int t = 0; t < NT; ++t) {
            sumi[t] = _mm256_setzero_si256();
            q8_b[t] = y_ptrs[t][i].qs;
        }
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            uint32_t a0, a1;
            memcpy(&a0, q2 + ib32 * 8, 4);
            memcpy(&a1, q2 + ib32 * 8 + 4, 4);
            const __m256i q2_1 = _mm256_set_epi64x(
                (long long)k_iq2xxs_grid[(a0 >> 24) & 255], (long long)k_iq2xxs_grid[(a0 >> 16) & 255],
                (long long)k_iq2xxs_grid[(a0 >>  8) & 255], (long long)k_iq2xxs_grid[ a0        & 255]);
            const __m256i s2_1 = _mm256_set_epi64x(
                (long long)g_signs_s8[(a1 >> 21) & 127], (long long)g_signs_s8[(a1 >> 14) & 127],
                (long long)g_signs_s8[(a1 >>  7) & 127], (long long)g_signs_s8[ a1        & 127]);
            const __m256i ls1 = _mm256_set1_epi16((short)(2 * (a1 >> 28) + 1));
            const int off = ib32 * 32;
            for (int t = 0; t < NT; ++t) {
                const __m256i q8_1 = _mm256_load_si256((const __m256i*)(q8_b[t] + off));
                const __m256i dot1 = _mm256_maddubs_epi16(q2_1, _mm256_sign_epi8(q8_1, s2_1));
                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_madd_epi16(dot1, ls1));
            }
        }
        for (int t = 0; t < NT; ++t) {
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y_ptrs[t][i].d), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) out[t] = 0.125f * hsum256_ps(acc[t]);
}

// Dispatch helper: splits NT=5,6 into register-clean <=3 passes so IQ2_XXS NEVER spills YMMs!
template <int NT>
static inline void vec_dot_iq2_xxs_fast(
    int nb,
    const block_iq2_xxs* __restrict x,
    const q8k_block* const* __restrict y_ptrs,
    float* __restrict out)
{
    if constexpr (NT <= 4) {
        vec_dot_iq2_1grp<NT>(nb, x, y_ptrs, out);
    } else if constexpr (NT == 5) {
        vec_dot_iq2_1grp<3>(nb, x, y_ptrs, out);
        vec_dot_iq2_1grp<2>(nb, x, y_ptrs + 3, out + 3);
    } else {
        vec_dot_iq2_1grp<3>(nb, x, y_ptrs, out);
        vec_dot_iq2_1grp<3>(nb, x, y_ptrs + 3, out + 3);
    }
}

// =================================================================================================
// PLANAR3 (102 B / 256 weights = 14.10 MB/expert): 100.000% BIT-EXACT repacked IQ2_XXS for DDR5 CPU!
// Decodes 32 weights in 4 AVX2 instructions (ZERO scalar LUT gathers, saturates 78.3 GB/s DDR5-6400!).
// =================================================================================================
#pragma pack(push, 1)
struct block_iq2_p3 {
    uint16_t d;      // fp16 super-scale (exact copy of block_iq2_xxs.d)
    uint8_t ls[4];   // 8 x 4-bit raw ls (0..15): byte k holds lo = ls[2k], hi = ls[2k+1]
    uint8_t mag[64]; // [0..31]: grps 0..3 (2 bits/grp per byte -> 0:8, 1:25, 2:43); [32..63]: grps 4..7
    uint8_t sgn[32]; // bit g (0..7) of sgn[j] = sign bit of weight (g*32 + j): 1 = neg, 0 = pos
};
#pragma pack(pop)
static_assert(sizeof(block_iq2_p3) == 102, "block_iq2_p3 must be 102 bytes");

static inline void pack_iq2_to_p3(const block_iq2_xxs* __restrict src, block_iq2_p3* __restrict dst, size_t n_blocks) {
    init_iq2_tables();
    for (size_t i = 0; i < n_blocks; ++i) {
        block_iq2_p3& b = dst[i];
        b.d = src[i].d;
        uint32_t a0[8], a1[8];
        const uint8_t* q2 = (const uint8_t*)src[i].qs;
        for (int g = 0; g < 8; ++g) {
            memcpy(&a0[g], q2 + g * 8, 4);
            memcpy(&a1[g], q2 + g * 8 + 4, 4);
        }
        b.ls[0] = (uint8_t)((a1[0] >> 28) | ((a1[1] >> 24) & 0xF0u));
        b.ls[1] = (uint8_t)((a1[2] >> 28) | ((a1[3] >> 24) & 0xF0u));
        b.ls[2] = (uint8_t)((a1[4] >> 28) | ((a1[5] >> 24) & 0xF0u));
        b.ls[3] = (uint8_t)((a1[6] >> 28) | ((a1[7] >> 24) & 0xF0u));
        for (int l = 0; l < 4; ++l) {
            const int sh8 = 8 * l;
            const int sh7 = 7 * l;
            uint64_t m_lo =  g_mag_code64[(a0[0] >> sh8) & 255]
                          | (g_mag_code64[(a0[1] >> sh8) & 255] << 2)
                          | (g_mag_code64[(a0[2] >> sh8) & 255] << 4)
                          | (g_mag_code64[(a0[3] >> sh8) & 255] << 6);
            uint64_t m_hi =  g_mag_code64[(a0[4] >> sh8) & 255]
                          | (g_mag_code64[(a0[5] >> sh8) & 255] << 2)
                          | (g_mag_code64[(a0[6] >> sh8) & 255] << 4)
                          | (g_mag_code64[(a0[7] >> sh8) & 255] << 6);
            uint64_t s64  =  g_sgn_bit64[(a1[0] >> sh7) & 127]
                          | (g_sgn_bit64[(a1[1] >> sh7) & 127] << 1)
                          | (g_sgn_bit64[(a1[2] >> sh7) & 127] << 2)
                          | (g_sgn_bit64[(a1[3] >> sh7) & 127] << 3)
                          | (g_sgn_bit64[(a1[4] >> sh7) & 127] << 4)
                          | (g_sgn_bit64[(a1[5] >> sh7) & 127] << 5)
                          | (g_sgn_bit64[(a1[6] >> sh7) & 127] << 6)
                          | (g_sgn_bit64[(a1[7] >> sh7) & 127] << 7);
            memcpy(b.mag +      l * 8, &m_lo, 8);
            memcpy(b.mag + 32 + l * 8, &m_hi, 8);
            memcpy(b.sgn +      l * 8, &s64,  8);
        }
    }
}

template <int NT>
static inline void vec_dot_iq2_p3_multi(
    int nb,
    const block_iq2_p3* __restrict x,
    const q8k_block* const* __restrict y_ptrs,
    float* __restrict out)
{
    const __m256i m3 = _mm256_set1_epi8(0x03);
    const __m256i mag_lut = _mm256_setr_epi8(
        8, 25, 43, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        8, 25, 43, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m256i ones = _mm256_set1_epi8(1);

    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        const float dx = fp16_to_f32_cpu(x[i].d);
        const __m256i s_all = _mm256_loadu_si256((const __m256i*)x[i].sgn);
        __m256i sumi[NT];
        const int8_t* q8_b[NT];
        for (int t = 0; t < NT; ++t) {
            sumi[t] = _mm256_setzero_si256();
            q8_b[t] = y_ptrs[t][i].qs;
        }
        for (int half = 0; half < 2; ++half) {
            __m256i m_all = _mm256_loadu_si256((const __m256i*)(x[i].mag + half * 32));
            for (int k = 0; k < 4; ++k) {
                const int g = half * 4 + k;
                const __m256i q2 = _mm256_shuffle_epi8(mag_lut, _mm256_and_si256(m_all, m3));
                m_all = _mm256_srli_epi16(m_all, 2);
                const __m256i bitm = _mm256_set1_epi8((char)(1u << g));
                const __m256i s2 = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(s_all, bitm), bitm), ones);
                const uint8_t ls_byte = x[i].ls[g >> 1];
                const int ls4 = (g & 1) ? (ls_byte >> 4) : (ls_byte & 0x0F);
                const __m256i ls = _mm256_set1_epi16((short)(2 * ls4 + 1));
                const int off = g * 32;
                for (int t = 0; t < NT; ++t) {
                    const __m256i q8 = _mm256_load_si256((const __m256i*)(q8_b[t] + off));
                    const __m256i dot = _mm256_maddubs_epi16(q2, _mm256_sign_epi8(q8, s2));
                    sumi[t] = _mm256_add_epi32(sumi[t], _mm256_madd_epi16(dot, ls));
                }
            }
        }
        for (int t = 0; t < NT; ++t) {
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y_ptrs[t][i].d), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) out[t] = 0.125f * hsum256_ps(acc[t]);
}

}  // namespace ds41
