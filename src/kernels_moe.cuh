// modelator: MoE kernels for the decode and verify paths that read each routed expert once per pass (one gate/up block
// per distinct expert computes every token of the pass that routes to it) and can split a layer's routed experts
// between the cards (hot experts: copies of some of a second-GPU layer's experts on the main GPU). Includes the other
// kernel headers in turn: kernels_verify.cuh -> kernels_prefill.cuh -> kernels_decode.cuh -> quant.cuh.
//
// Exactness: a token's result does not depend on the other tokens of the pass or on the order of the expert list, so a
// token gives the same bits in a 1-token step and in an N-token verify pass. Each (token, slot) contribution of the down
// projection is reduced over its 16 lanes to one value first, then each token sums its slots in slot order.
#pragma once
#include "kernels_verify.cuh"

constexpr int MOE_MAXU = NTV * NUSED + NTV;  // uses per pass: routed (token, slot) pairs + one shared use per token

// The uses of a pass. mode & 1: routed experts, mode & 2: the shared expert (slot NUSED of every token).
// side 0: all routed experts; side 1: only experts with hmap[id] >= 0 (weights indexed by hmap[id], the hot copies);
// side 2: only experts with hmap[id] < 0.
struct MoeUses {
    int n, nu;                       // uses; distinct experts (gate/up blocks, the shared expert counted once)
    short t[MOE_MAXU], e[MOE_MAXU];  // token, slot (NUSED: shared)
    int widx[MOE_MAXU];              // expert index into the weights (hot slot for side 1); -1 shared
    float w[MOE_MAXU];               // routing weight, or the shared gate
    unsigned int act[NTV];           // per token: bit e set if slot e (0..NUSED) is used
    unsigned char ufirst[MOE_MAXU], ucnt[MOE_MAXU];  // distinct expert u: its uses are ufirst[u] .. + ucnt[u] - 1
};

// warp 0 builds the use list (no atomics). Pair P = token * 8 + slot; lane L holds pair L (tokens 0..3, half A) and pair
// 32 + L (tokens 4..7, half B). Uses of one expert are consecutive in pair order, distinct experts in order of their
// first pair, the shared uses last. With NT <= 4 half B is empty and the list is the one-pair-per-lane list.
static_assert(NTV <= 8, "moe_build_uses covers 8 tokens x 8 slots");
DEVI void moe_build_uses(const MoeRoute* route, int NT, int mode, const int* hmap, int side, MoeUses& U) {
    const int lane = threadIdx.x & 31;
    const int e = lane & 7, tA = lane >> 3, tB = 4 + (lane >> 3);
    int idA = -1, idB = -1;
    bool okA = false, okB = false;
    if ((mode & 1) && tA < NT) {
        idA = route[tA].ids[e];
        okA = side == 0 || (side == 1 ? hmap[idA] >= 0 : hmap[idA] < 0);
    }
    if ((mode & 1) && tB < NT) {
        idB = route[tB].ids[e];
        okB = side == 0 || (side == 1 ? hmap[idB] >= 0 : hmap[idB] < 0);
    }
    const unsigned int mAA = __match_any_sync(0xffffffffu, okA ? idA : 0x10000 + lane);  // same expert in half A
    const unsigned int mBB = __match_any_sync(0xffffffffu, okB ? idB : 0x20000 + lane);  // same expert in half B
    unsigned int mAB = 0, mBA = 0;  // pair A: lanes whose B pair has its expert; pair B: lanes whose A pair has its expert
    const int qA = okA ? idA : -1, qB = okB ? idB : -2;
    if (__any_sync(0xffffffffu, okB)) {
        for (int i = 0; i < 32; ++i) {
            const int ai = __shfl_sync(0xffffffffu, qA, i), bi = __shfl_sync(0xffffffffu, qB, i);
            if (okA && bi == idA) mAB |= 1u << i;
            if (okB && ai == idB) mBA |= 1u << i;
        }
    }
    const unsigned int below = (1u << lane) - 1u;
    // leaders: the first pair of each expert (an A pair comes before every B pair)
    const bool leadA = okA && (mAA & below) == 0;
    const bool leadB = okB && mBA == 0 && (mBB & below) == 0;
    const unsigned int leadsA = __ballot_sync(0xffffffffu, leadA), leadsB = __ballot_sync(0xffffffffu, leadB);
    const int gA = leadA ? __popc(mAA) + __popc(mAB) : 0, gB = leadB ? __popc(mBB) : 0;
    int inA = gA, inB = gB;  // inclusive scans of the group sizes over the lanes, half A then half B
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int va = __shfl_up_sync(0xffffffffu, inA, o), vb = __shfl_up_sync(0xffffffffu, inB, o);
        if (lane >= o) { inA += va; inB += vb; }
    }
    const int exA = inA - gA, exB = inB - gB;
    const int totA = __shfl_sync(0xffffffffu, inA, 31), total = totA + __shfl_sync(0xffffffffu, inB, 31);
    // each pair's group start: its leader's scan value
    const int baseA = __shfl_sync(0xffffffffu, exA, __ffs(mAA) - 1);
    const int srcB = mBA ? __ffs(mBA) - 1 : __ffs(mBB) - 1;
    const int bA = __shfl_sync(0xffffffffu, exA, srcB), bB = __shfl_sync(0xffffffffu, exB, srcB);
    const int baseB = mBA ? bA : totA + bB;
    if (okA) {
        const int k = baseA + __popc(mAA & below);
        U.t[k] = (short)tA; U.e[k] = (short)e;
        U.widx[k] = side == 1 ? hmap[idA] : idA;
        U.w[k] = route[tA].w[e];
    }
    if (okB) {
        const int k = baseB + __popc(mBA) + __popc(mBB & below);
        U.t[k] = (short)tB; U.e[k] = (short)e;
        U.widx[k] = side == 1 ? hmap[idB] : idB;
        U.w[k] = route[tB].w[e];
    }
    if (leadA) {
        const int u = __popc(leadsA & below);
        U.ufirst[u] = (unsigned char)exA; U.ucnt[u] = (unsigned char)gA;
    }
    if (leadB) {
        const int u = __popc(leadsA) + __popc(leadsB & below);
        U.ufirst[u] = (unsigned char)(totA + exB); U.ucnt[u] = (unsigned char)gB;
    }
    const unsigned int okbA = __ballot_sync(0xffffffffu, okA), okbB = __ballot_sync(0xffffffffu, okB);
    const bool sh = (mode & 2) != 0;
    if (lane < NTV) {
        const unsigned int okb = lane < 4 ? okbA >> (lane * 8) : okbB >> ((lane - 4) * 8);
        U.act[lane] = (okb & 0xffu) | (sh && lane < NT ? (1u << NUSED) : 0u);
    }
    const int nu = __popc(leadsA) + __popc(leadsB);
    if (sh && lane < NT) {
        const int k = total + lane;
        U.t[k] = (short)lane; U.e[k] = (short)NUSED; U.widx[k] = -1; U.w[k] = route[lane].shared_gate;
    }
    if (lane == 0) {
        if (sh) { U.ufirst[nu] = (unsigned char)total; U.ucnt[nu] = (unsigned char)NT; }
        U.n = total + (sh ? NT : 0);
        U.nu = nu + (sh ? 1 : 0);
    }
}

// gate/up: grid (16 row blocks of 32, NT * NUSED + 1), block y = distinct expert y (blocks past the list exit).
// x: NT quantized inputs (NE each); h: per token (NUSED + 1) * FFE, slot e at blocks e * 16 .. e * 16 + 15.
// Dynamic shared memory: NT * (NE + 512) bytes.
constexpr int MOE_GU_SMEM_PER_T = NE + 64 * 4 * 2;
template <int TR, int TS>
__global__ void __launch_bounds__(256) k_moe_gu_d(const uint8_t* gate_r, const uint8_t* up_r, int rb_r, size_t estride_r,
                                                  const uint8_t* gate_s, const uint8_t* up_s, int rb_s,
                                                  const MoeRoute* route, int NT, int mode, const int* hmap, int side,
                                                  Q8 x, Q8 h) {
    extern __shared__ __align__(16) int8_t smem_gu[];
    __shared__ MoeUses U;
    __shared__ float hrow[NTV][32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    // the inputs of all NT tokens (contiguous) load while warp 0 builds the use list
    int8_t* xq = smem_gu;
    float* xd = (float*)(smem_gu + NT * NE);
    float* xs = xd + NT * 64;
    for (int i = threadIdx.x; i < NT * NE / 16; i += 256) ((int4*)xq)[i] = ((const int4*)x.q)[i];
    for (int i = threadIdx.x; i < NT * 64; i += 256) { xd[i] = x.d[i]; xs[i] = x.s[i]; }
    if (warp == 0) moe_build_uses(route, NT, mode, hmap, side, U);
    __syncthreads();
    const int u = blockIdx.y;
    if (u >= U.nu) return;
    const int first = U.ufirst[u], cnt = U.ucnt[u];
    const bool shared = U.e[first] == NUSED;
    const uint8_t *G, *Up;
    int rb;
    if (shared) { G = gate_s; Up = up_s; rb = rb_s; }
    else { const size_t off = (size_t)U.widx[first] * estride_r; G = gate_r + off; Up = up_r + off; rb = rb_r; }
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int rl = warp * 4 + rr;
        const int r = blockIdx.x * 32 + rl;
        const uint8_t* gw = G + (size_t)r * rb;
        const uint8_t* uw = Up + (size_t)r * rb;
        for (int k = 0; k < cnt; ++k) {
            const int t = U.t[first + k];
            float ag = 0.f, au = 0.f;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int it = lane + 32 * i;
                const int4* p4 = (const int4*)(xq + t * NE + it * 32);
                const int4 a = p4[0], b = p4[1];
                const int xv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
                const float dd = xd[t * 64 + it], ss = xs[t * 64 + it];
                if (shared) { ag += dot_item<TS>(gw, it, xv, dd, ss); au += dot_item<TS>(uw, it, xv, dd, ss); }
                else { ag += dot_item<TR>(gw, it, xv, dd, ss); au += dot_item<TR>(uw, it, xv, dd, ss); }
            }
            ag = warp_sum(ag); au = warp_sum(au);
            if (lane == 0) hrow[k][rl] = __fmul_rn(siluf_(ag), au);
        }
    }
    __syncthreads();
    if (warp < cnt) {
        const int t = U.t[first + warp], e = U.e[first + warp];
        const Q8 ht{h.q + (size_t)t * (NUSED + 1) * FFE, h.d + t * (NUSED + 1) * 16, h.s + t * (NUSED + 1) * 16};
        store_q8_block(ht, e * 16 + blockIdx.x, hrow[warp][lane]);
    }
}

// k_moe_gu_d with each weight item unpacked once per row (WI<T>) and dotted with every token that uses the expert:
// the same per-token sums in the same order (WI::dot = dot_item bit for bit). MODELATOR_MOEWI.
template <class W>
DEVI void gu_rows_w(const uint8_t* G, const uint8_t* Up, int rb, int r0, int warp, int lane, int cnt, const short* ut,
                    const int8_t* xq, const float* xd, const float* xs, float (*hrow)[32]) {
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int rl = warp * 4 + rr;
        const int r = r0 + rl;
        const uint8_t* gw = G + (size_t)r * rb;
        const uint8_t* uw = Up + (size_t)r * rb;
        W wg[2], wu[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) { wg[i].load(gw, lane + 32 * i); wu[i].load(uw, lane + 32 * i); }
        for (int k = 0; k < cnt; ++k) {
            const int t = ut[k];
            float ag = 0.f, au = 0.f;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int it = lane + 32 * i;
                const int4* p4 = (const int4*)(xq + t * NE + it * 32);
                const int4 a = p4[0], b = p4[1];
                const int xv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
                const float dd = xd[t * 64 + it], ss = xs[t * 64 + it];
                ag += wg[i].dot(xv, dd, ss); au += wu[i].dot(xv, dd, ss);
            }
            ag = warp_sum(ag); au = warp_sum(au);
            if (lane == 0) hrow[k][rl] = __fmul_rn(siluf_(ag), au);
        }
    }
}
template <int TR, int TS>
__global__ void __launch_bounds__(256) k_moe_gu_dw(const uint8_t* gate_r, const uint8_t* up_r, int rb_r, size_t estride_r,
                                                   const uint8_t* gate_s, const uint8_t* up_s, int rb_s,
                                                   const MoeRoute* route, int NT, int mode, const int* hmap, int side,
                                                   Q8 x, Q8 h) {
    extern __shared__ __align__(16) int8_t smem_gu[];
    __shared__ MoeUses U;
    __shared__ float hrow[NTV][32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int8_t* xq = smem_gu;
    float* xd = (float*)(smem_gu + NT * NE);
    float* xs = xd + NT * 64;
    for (int i = threadIdx.x; i < NT * NE / 16; i += 256) ((int4*)xq)[i] = ((const int4*)x.q)[i];
    for (int i = threadIdx.x; i < NT * 64; i += 256) { xd[i] = x.d[i]; xs[i] = x.s[i]; }
    if (warp == 0) moe_build_uses(route, NT, mode, hmap, side, U);
    __syncthreads();
    const int u = blockIdx.y;
    if (u >= U.nu) return;
    const int first = U.ufirst[u], cnt = U.ucnt[u];
    if (U.e[first] == NUSED)
        gu_rows_w<WI<TS>>(gate_s, up_s, rb_s, blockIdx.x * 32, warp, lane, cnt, U.t + first, xq, xd, xs, hrow);
    else {
        const size_t off = (size_t)U.widx[first] * estride_r;
        gu_rows_w<WI<TR>>(gate_r + off, up_r + off, rb_r, blockIdx.x * 32, warp, lane, cnt, U.t + first, xq, xd, xs, hrow);
    }
    __syncthreads();
    if (warp < cnt) {
        const int t = U.t[first + warp], e = U.e[first + warp];
        const Q8 ht{h.q + (size_t)t * (NUSED + 1) * FFE, h.d + t * (NUSED + 1) * 16, h.s + t * (NUSED + 1) * 16};
        store_q8_block(ht, e * 16 + blockIdx.x, hrow[warp][lane]);
    }
}

// down: grid NE / 8, each warp one output row j for all NT tokens; the two half-warps take alternate uses (uses of one
// expert are consecutive, so a row read twice is served by L1). mode & 4: add ext (the other card's partial).
// res != nullptr: res[t] += acc * 2 * sigmoid(inject[t]) per hc stream; else out_partial[t * NE + j] = acc.
// Dynamic shared memory: NT * MOE_DN_SMEM_PER_T bytes (the pass's h).
constexpr int MOE_DN_SMEM_PER_T = (NUSED + 1) * FFE + (NUSED + 1) * (FFE / 32) * 4 * 2;
template <int TR, int TS>
__global__ void __launch_bounds__(256) k_moe_dn_d(const uint8_t* down_r, int rb_r, size_t estride_r, const uint8_t* down_s,
                                                  int rb_s, const MoeRoute* route, int NT, int mode, const int* hmap,
                                                  int side, Q8 h, const float* ext, float* res, const float* inject,
                                                  float* out_partial) {
    pdl_trigger();
    constexpr int NIT = FFE / 32;
    extern __shared__ __align__(16) int8_t smem_dn[];
    __shared__ MoeUses U;
    __shared__ float c[8][NTV][NUSED + 1];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp == 0) moe_build_uses(route, NT, mode, hmap, side, U);
    int8_t* xq = smem_dn;
    float* xd = (float*)(smem_dn + NT * (NUSED + 1) * FFE);
    float* xs = xd + NT * (NUSED + 1) * NIT;
    for (int i = threadIdx.x; i < NT * (NUSED + 1) * FFE / 16; i += 256) ((int4*)xq)[i] = ((const int4*)h.q)[i];
    for (int i = threadIdx.x; i < NT * (NUSED + 1) * NIT; i += 256) { xd[i] = h.d[i]; xs[i] = h.s[i]; }
    __syncthreads();
    const int j = blockIdx.x * 8 + warp;
    const int g = lane >> 4, it = lane & 15;
    for (int base = 0; base < U.n; base += 2) {
        const int k = base + g;
        float v = 0.f;
        int t = 0, e = 0;
        if (k < U.n) {
            t = U.t[k]; e = U.e[k];
            const int hb = t * (NUSED + 1) + e;
            const int4* p4 = (const int4*)(xq + hb * FFE + it * 32);
            const int4 a = p4[0], b = p4[1];
            const int xv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            const float dd = xd[hb * NIT + it], ss = xs[hb * NIT + it];
            if (e == NUSED) v = dot_item<TS>(down_s + (size_t)j * rb_s, it, xv, dd, ss);
            else v = dot_item<TR>(down_r + (size_t)U.widx[k] * estride_r + (size_t)j * rb_r, it, xv, dd, ss);
        }
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (it == 0 && k < U.n) c[warp][t][e] = __fmul_rn(v, U.w[k]);
    }
    __syncwarp();
    if (lane < NT) {
        const int t = lane;
        const unsigned int act = U.act[t];
        float acc = 0.f;
        for (int e = 0; e <= NUSED; ++e) if ((act >> e) & 1u) acc = __fadd_rn(acc, c[warp][t][e]);
        if (mode & 4) acc = __fadd_rn(acc, ext[(size_t)t * NE + j]);
        if (res) {
#pragma unroll
            for (int s = 0; s < HC; ++s) {
                float* r = res + (size_t)t * HCD + s * NE + j;
                *r = __fmaf_rn(acc * 2.f, sigmoidf_(inject[t * 260 + s]), *r);
            }
        } else {
            out_partial[(size_t)t * NE + j] = acc;
        }
    }
}

// k_moe_dn_d with each half-warp taking one distinct expert at a time: its weight item (row j) unpacked once (WI<T>)
// and dotted with every use of that expert. Each use's value, its 16-lane reduction and the per-token sum in slot
// order are those of k_moe_dn_d (WI::dot = dot_item bit for bit). MODELATOR_MOEWI.
template <int TR, int TS>
__global__ void __launch_bounds__(256) k_moe_dn_dw(const uint8_t* down_r, int rb_r, size_t estride_r, const uint8_t* down_s,
                                                   int rb_s, const MoeRoute* route, int NT, int mode, const int* hmap,
                                                   int side, Q8 h, const float* ext, float* res, const float* inject,
                                                   float* out_partial) {
    pdl_trigger();
    constexpr int NIT = FFE / 32;
    extern __shared__ __align__(16) int8_t smem_dn[];
    __shared__ MoeUses U;
    __shared__ float c[8][NTV][NUSED + 1];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp == 0) moe_build_uses(route, NT, mode, hmap, side, U);
    int8_t* xq = smem_dn;
    float* xd = (float*)(smem_dn + NT * (NUSED + 1) * FFE);
    float* xs = xd + NT * (NUSED + 1) * NIT;
    for (int i = threadIdx.x; i < NT * (NUSED + 1) * FFE / 16; i += 256) ((int4*)xq)[i] = ((const int4*)h.q)[i];
    for (int i = threadIdx.x; i < NT * (NUSED + 1) * NIT; i += 256) { xd[i] = h.d[i]; xs[i] = h.s[i]; }
    __syncthreads();
    const int j = blockIdx.x * 8 + warp;
    const int g = lane >> 4, it = lane & 15;
    for (int ub = 0; ub < U.nu; ub += 2) {
        const int u = ub + g;
        const bool have = u < U.nu;
        const int first = have ? U.ufirst[u] : 0, cnt = have ? U.ucnt[u] : 0;
        const int cnt_o = ub + (g ^ 1) < U.nu ? U.ucnt[ub + (g ^ 1)] : 0;
        const int maxcnt = max(cnt, cnt_o);
        const bool shared = have && U.e[first] == NUSED;
        WI<TS> ws;
        WI<TR> wr;
        if (have) {
            if (shared) ws.load(down_s + (size_t)j * rb_s, it);
            else wr.load(down_r + (size_t)U.widx[first] * estride_r + (size_t)j * rb_r, it);
        }
        for (int kk = 0; kk < maxcnt; ++kk) {
            const int k = first + kk;
            float v = 0.f;
            int t = 0, e = 0;
            if (kk < cnt) {
                t = U.t[k]; e = U.e[k];
                const int hb = t * (NUSED + 1) + e;
                const int4* p4 = (const int4*)(xq + hb * FFE + it * 32);
                const int4 a = p4[0], b = p4[1];
                const int xv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
                const float dd = xd[hb * NIT + it], ss = xs[hb * NIT + it];
                v = shared ? ws.dot(xv, dd, ss) : wr.dot(xv, dd, ss);
            }
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (it == 0 && kk < cnt) c[warp][t][e] = __fmul_rn(v, U.w[k]);
        }
    }
    __syncwarp();
    if (lane < NT) {
        const int t = lane;
        const unsigned int act = U.act[t];
        float acc = 0.f;
        for (int e = 0; e <= NUSED; ++e) if ((act >> e) & 1u) acc = __fadd_rn(acc, c[warp][t][e]);
        if (mode & 4) acc = __fadd_rn(acc, ext[(size_t)t * NE + j]);
        if (res) {
#pragma unroll
            for (int s = 0; s < HC; ++s) {
                float* r = res + (size_t)t * HCD + s * NE + j;
                *r = __fmaf_rn(acc * 2.f, sigmoidf_(inject[t * 260 + s]), *r);
            }
        } else {
            out_partial[(size_t)t * NE + j] = acc;
        }
    }
}

// routing statistics: count each routed expert of NT tokens (layer's 256 counters)
__global__ void k_route_count(const MoeRoute* route, int NT, int* counts) {
    const int t = threadIdx.x >> 3, e = threadIdx.x & 7;
    if (t < NT) atomicAdd(&counts[route[t].ids[e]], 1);
}

// test helper: quantize rows of K floats into a Q8 (grid (K / 256, rows), 256 threads: one warp per 32-value block)
__global__ void k_quant_rows(const float* x, int K, Q8 out) {
    const int row = blockIdx.y, b = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (b * 32 >= K) return;
    const Q8 o{out.q + (size_t)row * K, out.d + (size_t)row * (K / 32), out.s + (size_t)row * (K / 32)};
    store_q8_block(o, b, x[(size_t)row * K + b * 32 + (threadIdx.x & 31)]);
}
