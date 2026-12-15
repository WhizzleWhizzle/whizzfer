// Sampling: temperature, top_k, top_p and a seed, exact and the same with and without drafting.
//
// Gumbel-max with counter-based noise. The token at absolute position p is
//     argmax over the kept set S of  (l_v - max) / T + G(seed, p, v),   G = -log(-log(u)), u = hash(seed, p, v)
// S: the top_k largest logits (0 = all of them), then the smallest top set of those whose tempered probability mass is
// >= top_p (the order of HF transformers and vLLM: temperature, top_k, top_p). Given the tokens before p, G(seed, p, .)
// is fresh noise, so the token is an exact sample of softmax(l/T) over S. The noise depends only on (seed, position,
// token id), so a verify row samples the same token a plain step would: accepting drafts while they equal the samples
// keeps the sequence of plain sampling, token for token. Drafts use the same noise (coupled drafting): a draft head
// close to the model drafts the token the model will sample, so sampling keeps most of greedy drafting's acceptance.
//
// Two kernels per batch of rows (rows = verify rows, or one draft / decode row):
//   k_samp_scan  (many blocks per row): the fixed-point tempered mass of every token (integer sums: deterministic)
//                and the compacted ids of the tokens that can still win (the rest are > SAMP_CUT below the max in
//                l/T, further than the noise's whole range);
//   k_samp_pick  (one block per row): radix selection of the top_k and top_p cuts among those candidates (unique
//                64-bit keys: logit, then lower id first), then the Gumbel argmax over the kept ones. Writes the token
//                into the low half of the row's argmax key (the high half keeps the max for the confidence kernels).
#pragma once

struct SampPar {
    float inv_t;              // 1 / temperature
    float top_p;              // 1: off
    int top_k;                // 0: off
    int pad;
    unsigned long long seed;
};

// 23-bit uniforms in (0, 1): G lies in [-2.81, 16.64]; a token more than 19.5 below the max (in l/T) can never win
constexpr float SAMP_CUT = 24.f;

DEVI unsigned long long splitmix64(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
DEVI float gumbel_noise(unsigned long long seed, int pos, int v) {
    const unsigned long long h = splitmix64(seed ^ splitmix64(((unsigned long long)(unsigned)pos << 32) | (unsigned)v));
    const float u = ((float)(unsigned)(h >> 41) + 0.5f) * (1.f / 8388608.f);  // (k + 0.5) / 2^23, exact in float
    return -logf(-logf(u));
}
DEVI unsigned long long mass_fx(float d) { return (unsigned long long)(__expf(d) * 1099511627776.f); }  // exact: x 2^40

// rows y = blockIdx.y of logits (stride n): mass sums into zsum[y], candidate keys into cand + y * cand_ld (count cnt[y])
// zsum and cnt are zero on entry (k_samp_pick resets them)
__global__ void __launch_bounds__(256) k_samp_scan(const float* logits, int n, const unsigned long long* best,
                                                   const SampPar* sp, unsigned long long* cand, int cand_ld, int* cnt,
                                                   unsigned long long* zsum) {
    const int row = blockIdx.y;
    logits += (size_t)row * n;
    cand += (size_t)row * cand_ld;
    const float mx = key2f(best[row]), it = sp->inv_t;
    const int lane = threadIdx.x & 31;
    unsigned long long z = 0;
    for (int base = blockIdx.x * 256; base < n; base += gridDim.x * 256) {
        const int i = base + threadIdx.x;
        float l = -INFINITY, d = -INFINITY;
        if (i < n) { l = logits[i]; d = (l - mx) * it; z += mass_fx(d); }
        const bool c = i < n && d >= -SAMP_CUT;
        const unsigned m = __ballot_sync(0xffffffffu, c);
        if (m) {
            int at = 0;
            if (lane == 0) at = atomicAdd(cnt + row, __popc(m));
            at = __shfl_sync(0xffffffffu, at, 0);
            if (c) cand[at + __popc(m & ((1u << lane) - 1u))] = ((unsigned long long)f2key(l) << 32) | (0xFFFFFFFFu - (unsigned)i);
        }
    }
    for (int o = 16; o > 0; o >>= 1) z += __shfl_xor_sync(0xffffffffu, z, o);
    if (lane == 0 && z) atomicAdd(zsum + row, z);
}

// block-wide (1024 threads) radix selection over the n unique keys k[] that are >= lo, from the largest down:
// mode 0: the key of rank `want` (1 = largest); mode 1: the first key at which the running tempered mass reaches
// `want` (returns lo if the keys' total mass stays below it). 8 rounds of 8 bits; counts / masses in shared memory.
DEVI unsigned long long radix_cut(const unsigned long long* k, int n, unsigned long long lo, unsigned long long want,
                                  int mode, float mx, float it, unsigned long long* hist, unsigned long long* sh) {
    unsigned long long prefix = 0, mask = 0, rem = want;
    for (int shift = 56; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const unsigned long long key = k[i];
            if (key < lo || (key & mask) != prefix) continue;
            const unsigned long long w = mode == 0 ? 1ull : mass_fx((key2f(key) - mx) * it);
            atomicAdd(hist + ((key >> shift) & 255), w);
        }
        __syncthreads();
        if (threadIdx.x < 32) {  // warp 0: lane L holds digits 255 - 8L .. 248 - 8L (lane 0 the largest)
            const int lane = threadIdx.x;
            unsigned long long s = 0;
            for (int j = 0; j < 8; ++j) s += hist[255 - 8 * lane - j];
            unsigned long long ex = s;  // inclusive prefix over lanes (from the top)
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned long long t = __shfl_up_sync(0xffffffffu, ex, o);
                if (lane >= o) ex += t;
            }
            const unsigned long long above = ex - s;
            const bool here = above < rem && ex >= rem;
            const unsigned hm = __ballot_sync(0xffffffffu, here);
            if (hm == 0) {  // total below want (mode 1 only): keep every key >= lo
                if (lane == 0) sh[0] = 1, sh[1] = 0;
            } else if (lane == __ffs(hm) - 1) {
                unsigned long long acc = above;
                int d = 255 - 8 * lane;
                for (int j = 0; j < 8; ++j, --d) {
                    const unsigned long long h = hist[d];
                    if (acc + h >= rem) break;
                    acc += h;
                }
                sh[0] = 0; sh[1] = (unsigned long long)d; sh[2] = rem - acc;
            }
        }
        __syncthreads();
        if (sh[0]) { __syncthreads(); return lo; }
        prefix |= sh[1] << shift;
        mask |= 255ull << shift;
        rem = sh[2];
        __syncthreads();
    }
    return prefix;
}

// one block (1024 threads) per row: the cuts, then the Gumbel argmax over the kept candidates. pos of row y's sampled
// token: pos_p[y * pos_step] + pos_add + y * pos_row. conf (if non-null): the kept-set probability of the sampled token.
__global__ void __launch_bounds__(1024) k_samp_pick(const float* logits, int nv, unsigned long long* best,
                                                    const SampPar* sp, const int* pos_p, int pos_step, int pos_add,
                                                    int pos_row, const unsigned long long* cand, int cand_ld, int* cnt,
                                                    unsigned long long* zsum, float* conf, const int* vmap) {
    __shared__ unsigned long long hist[256], sh[4], red[32], zred[32];
    const int row = blockIdx.x;
    const unsigned long long* k = cand + (size_t)row * cand_ld;
    const int n = cnt[row];
    const unsigned long long z_all = zsum[row];
    const SampPar P = *sp;
    const float mx = key2f(best[row]), it = P.inv_t;
    const int pos = pos_p[row * pos_step] + pos_add + row * pos_row;
    __syncthreads();
    if (threadIdx.x == 0) { cnt[row] = 0; zsum[row] = 0; }  // ready for the next scan
    unsigned long long tau = 0;
    unsigned long long zk = z_all;
    if (P.top_k > 0) {
        if (n > P.top_k) tau = radix_cut(k, n, 0, (unsigned long long)P.top_k, 0, mx, it, hist, sh);
        unsigned long long z = 0;  // the top_k set's mass (candidates only: the rest is < top_k * e^-24 of the max)
        for (int i = threadIdx.x; i < n; i += blockDim.x) if (k[i] >= tau) z += mass_fx((key2f(k[i]) - mx) * it);
        for (int o = 16; o > 0; o >>= 1) z += __shfl_xor_sync(0xffffffffu, z, o);
        if ((threadIdx.x & 31) == 0) zred[threadIdx.x >> 5] = z;
        __syncthreads();
        if (threadIdx.x < 32) {
            unsigned long long t = zred[threadIdx.x];
            for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
            if (threadIdx.x == 0) sh[3] = t;
        }
        __syncthreads();
        zk = sh[3];
        __syncthreads();
    }
    if (P.top_p < 1.f) {
        const unsigned long long want = (unsigned long long)ceil((double)P.top_p * (double)zk);
        if (want > 0) tau = radix_cut(k, n, tau, want, 1, mx, it, hist, sh);
    }
    // Gumbel argmax over the kept keys (and their mass, for the confidence)
    unsigned long long bk = 0, z = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const unsigned long long key = k[i];
        if (key < tau) continue;
        const int v = (int)(0xFFFFFFFFu - (unsigned)(key & 0xFFFFFFFFu));
        const float d = (key2f(key) - mx) * it;
        if (conf) z += mass_fx(d);
        const unsigned long long s = ((unsigned long long)f2key(d + gumbel_noise(P.seed, pos, vmap ? vmap[v] : v)) << 32) | (key & 0xFFFFFFFFu);
        bk = s > bk ? s : bk;
    }
    for (int o = 16; o > 0; o >>= 1) {
        const unsigned long long t = __shfl_xor_sync(0xffffffffu, bk, o);
        bk = t > bk ? t : bk;
        z += __shfl_xor_sync(0xffffffffu, z, o);
    }
    if ((threadIdx.x & 31) == 0) { red[threadIdx.x >> 5] = bk; zred[threadIdx.x >> 5] = z; }
    __syncthreads();
    if (threadIdx.x < 32) {
        unsigned long long b = red[threadIdx.x], t = zred[threadIdx.x];
        for (int o = 16; o > 0; o >>= 1) {
            const unsigned long long u = __shfl_xor_sync(0xffffffffu, b, o);
            b = u > b ? u : b;
            t += __shfl_xor_sync(0xffffffffu, t, o);
        }
        if (threadIdx.x == 0) {
            const unsigned int low = (unsigned int)(b & 0xFFFFFFFFu);
            if (conf) {  // probability of the sampled token in the kept set
                const int v = (int)(0xFFFFFFFFu - low);
                const double m = (double)mass_fx((logits[(size_t)row * nv + v] - mx) * it);
                conf[row] = t ? (float)(m / (double)t) : 1.f;
            }
            best[row] = (best[row] & 0xFFFFFFFF00000000ull) | low;
        }
    }
}

// sampling form of k_conf: p_j = the kept-set probability of draft j's sampled token (k_samp_pick's conf)
__global__ void k_conf_s(const float* pj, int j, int K, int* io, const float* par, cudaGraphConditionalHandle h, int use_h) {
    if (threadIdx.x != 0) return;
    const float prev = j == 0 ? 1.f : __int_as_float(io[IO_CONF + j - 1]);
    const float chain = prev * *pj;
    io[IO_CONF + j] = __float_as_int(chain);
    if (j + 1 < K) {
        const int go = chain >= par[0] ? 1 : 0;
        io[IO_GO + j + 1] = go;
        if (use_h) cudaGraphSetConditional(h, go);
    }
}
