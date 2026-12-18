"""Numba kernels for mistral5_ref.py: the arithmetic of its NumPy path, with weights decoded on the fly instead of
converted to float32 copies, so a token reads each stored byte once (bf16, fp8 codes, packed MXFP4).

  mm_*   y = x @ W.T for a few rows of x: each thread decodes one weight row into a small buffer and dots it with
         every row of x (decode-time matrix-vector products; memory bound).
  deq_*  decode rows r0:r1 of W to float32, for BLAS when x has many rows (prefill).
  gdp_scan  the gated DeltaProduct recurrence, parallel over heads.

Decoding is exact (same float32 values as the NumPy path); dot products sum in a different order.
Self-test against the NumPy path on real weights: python mistral5_fast.py F:/LLM/mistral5-nano
"""
import os
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")  # idle OpenMP threads sleep (see mistral5_ref.py)
import numpy as np  # noqa: E402
from numba import njit, prange  # noqa: E402

FM = {"reassoc", "contract", "nsz"}  # lets the dot-product loops use SIMD partial sums
RB = 8  # weight rows per parallel work item


@njit(inline="always", fastmath=FM)
def _dot_rows(f, x, out, n):
    M, K = x.shape
    for m in range(M):
        acc = np.float32(0.0)
        for k in range(K):
            acc += f[k] * x[m, k]
        out[m, n] = acc


@njit(inline="always")
def _bf16_row(w, n, u):
    for k in range(w.shape[1]):
        u[k] = np.uint32(w[n, k]) << np.uint32(16)


@njit(inline="always")
def _fp8_row(codes, scale, lut, n, f):
    for g in range(codes.shape[1] // 32):
        s = scale[n, g]
        for j in range(32):
            f[g * 32 + j] = lut[codes[n, g * 32 + j]] * s


@njit(inline="always")
def _fp4_row(w, sc, lut4, e8m0, n, f):
    for g in range(w.shape[1] // 16):
        s = e8m0[sc[n, g]]
        for j in range(16):
            b = w[n, g * 16 + j]
            f[g * 32 + 2 * j] = lut4[b & 15] * s       # even element in the low nibble
            f[g * 32 + 2 * j + 1] = lut4[b >> 4] * s


@njit(parallel=True, fastmath=FM, cache=True)
def mm_bf16(w, x, out):
    N, K = w.shape
    for b in prange((N + RB - 1) // RB):
        u = np.empty(K, np.uint32)
        f = u.view(np.float32)
        for n in range(b * RB, min(N, b * RB + RB)):
            _bf16_row(w, n, u)
            _dot_rows(f, x, out, n)


@njit(parallel=True, fastmath=FM, cache=True)
def mm_fp8(codes, scale, lut, x, out):
    N, K = codes.shape
    for b in prange((N + RB - 1) // RB):
        f = np.empty(K, np.float32)
        for n in range(b * RB, min(N, b * RB + RB)):
            _fp8_row(codes, scale, lut, n, f)
            _dot_rows(f, x, out, n)


@njit(parallel=True, fastmath=FM, cache=True)
def mm_fp4(w, sc, lut4, e8m0, x, out):
    N = w.shape[0]
    K = w.shape[1] * 2
    for b in prange((N + RB - 1) // RB):
        f = np.empty(K, np.float32)
        for n in range(b * RB, min(N, b * RB + RB)):
            _fp4_row(w, sc, lut4, e8m0, n, f)
            _dot_rows(f, x, out, n)


@njit(parallel=True, cache=True)
def deq_bf16(w, r0, r1, out):
    for i in prange(r1 - r0):
        _bf16_row(w, r0 + i, out[i].view(np.uint32))


@njit(parallel=True, cache=True)
def deq_fp8(codes, scale, lut, r0, r1, out):
    for i in prange(r1 - r0):
        _fp8_row(codes, scale, lut, r0 + i, out[i])


@njit(parallel=True, cache=True)
def deq_fp4(w, sc, lut4, e8m0, r0, r1, out):
    for i in prange(r1 - r0):
        _fp4_row(w, sc, lut4, e8m0, r0 + i, out[i])


@njit(parallel=True, cache=True)
def mxfp8_rows(x, out):
    """Dynamic MXFP8 quantize-dequantize of activations, bit-identical to mistral5_ref.mxfp8: per 32 values an E8M0
    scale 2^e8 (the smallest power of two >= amax / 448, by the same exponent rule), values rounded to fp8 e4m3
    (nearest even, clipped to +-448) at that scale. x and out are [R, K] float32, K a multiple of 32."""
    R, K = x.shape
    G = K // 32
    for r in prange(R):
        t = np.empty(G, np.float32)
        tu = t.view(np.uint32)
        sc = np.empty(G, np.uint32)
        iv = np.empty(G, np.uint32)
        v = np.empty(K, np.float32)
        vu = v.view(np.uint32)
        for g in range(G):
            amax = np.float32(0.0)
            for j in range(g * 32, g * 32 + 32):
                amax = max(amax, abs(x[r, j]))
            t[g] = amax * np.float32(1.0 / 448.0)
        for g in range(G):
            e = np.int64((tu[g] >> 23) & 0xFF)
            m = np.int64(tu[g] & 0x7FFFFF)
            e8 = e + (1 if (m != 0 and (e != 0 or m > 0x400000)) else 0)
            e8 = min(e8, 254)
            sc[g] = np.uint32(e8 << 23)
            iv[g] = np.uint32(0) if e8 == 0 else np.uint32((254 - e8) << 23)
        scf = sc.view(np.float32)
        ivf = iv.view(np.float32)
        for k in range(K):
            y = x[r, k] * ivf[k // 32]
            y = min(max(y, np.float32(-448.0)), np.float32(448.0))
            if abs(y) < np.float32(0.015625):        # fp8 subnormals: multiples of 2^-9
                v[k] = np.float32(np.copysign(np.rint(abs(y) * np.float32(512.0)) / np.float32(512.0), y))
            else:                                     # normals: keep 3 mantissa bits, ties to even
                v[k] = y
                b = vu[k]
                vu[k] = (b + np.uint32(0x7FFFF) + ((b >> np.uint32(20)) & np.uint32(1))) & np.uint32(0xFFF00000)
        for k in range(K):
            out[r, k] = v[k] * scf[k // 32]


@njit(parallel=True, fastmath=FM, cache=True)
def gdp_scan(S, q, k, v, alpha, beta, out):
    """S [H, V, K] (updated in place); q [T, H, K]; k [T, H, NH, K]; v [T, H, NH, V]; alpha [T, H]; beta [T, H, NH];
    out [T, H, V]. Per token: S *= alpha; for each Householder step j: S += beta_j (v_j - S k_j) k_j^T; out = S q."""
    T, H, NH, K = k.shape
    V = v.shape[3]
    for h in prange(H):
        u = np.empty(V, np.float32)
        for t in range(T):
            a = alpha[t, h]
            for i in range(V):
                for c in range(K):
                    S[h, i, c] *= a
            for j in range(NH):
                bj = beta[t, h, j]
                for i in range(V):
                    acc = np.float32(0.0)
                    for c in range(K):
                        acc += S[h, i, c] * k[t, h, j, c]
                    u[i] = bj * (v[t, h, j, i] - acc)
                for i in range(V):
                    ui = u[i]
                    for c in range(K):
                        S[h, i, c] += ui * k[t, h, j, c]
            for i in range(V):
                acc = np.float32(0.0)
                for c in range(K):
                    acc += S[h, i, c] * q[t, h, c]
                out[t, h, i] = acc


def selftest(model_dir):
    """Decode kernels must match the NumPy path bit for bit; products to float32 rounding."""
    import os
    import sys
    import time
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import mistral5_ref as R
    W = R.Weights(model_dir)
    rng = np.random.default_rng(0)
    ok = True

    def check(tag, got, ref, exact):
        nonlocal ok
        if exact:
            bad = int(np.sum(got.view(np.uint32) != ref.view(np.uint32)))
            ok &= bad == 0
            print(f"{tag}: {bad} of {ref.size} values differ")
        else:
            err = float(np.abs(got - ref).max() / (np.abs(ref).max() + 1e-30))
            ok &= err < 1e-5
            print(f"{tag}: max error / max value {err:.2e}")

    # bf16
    name = "layers.0.attention.wq.weight"
    w = np.asarray(W.raw(name))
    ref = W.f32(name)
    out = np.empty((200, w.shape[1]), np.float32)
    deq_bf16(w, 100, 300, out)
    check("deq_bf16", out, ref[100:300], True)
    for M in (1, 5):
        x = rng.standard_normal((M, w.shape[1])).astype(np.float32)
        y = np.empty((M, w.shape[0]), np.float32)
        mm_bf16(w, x, y)
        check(f"mm_bf16 M={M}", y, x @ ref.T, False)
    # fp8 weights (attention wq of the first attention layer)
    name = "layers.5.attention.wq"
    wf = W.f32(name + ".weight")
    qs = W.f32(name + ".qscale_weight")
    n, k = wf.shape
    codes = np.ascontiguousarray(np.clip(wf.reshape(n, k // 32, 32) / qs[..., None], -448, 448)
                                 .astype(R.FP8).view(np.uint8).reshape(n, k))
    ref = (R.fp8(wf.reshape(n, k // 32, 32) / qs[..., None]) * qs[..., None]).reshape(n, k)
    out = np.empty((n, k), np.float32)
    deq_fp8(codes, qs, R.FP8_LUT, 0, n, out)
    check("deq_fp8", out, ref, True)
    x = rng.standard_normal((3, k)).astype(np.float32)
    y = np.empty((3, n), np.float32)
    mm_fp8(codes, qs, R.FP8_LUT, x, y)
    check("mm_fp8 M=3", y, x @ ref.T, False)
    # MXFP4 experts
    for part in ("w1", "w2"):
        e = f"layers.5.experts.7.{part}."
        wq, sc = np.asarray(W.raw(e + "weight")), np.asarray(W.raw(e + "weight_scale"))
        ref = R.mxfp4(wq, sc)
        out = np.empty(ref.shape, np.float32)
        deq_fp4(wq, sc, R.E2M1, R.E8M0, 0, ref.shape[0], out)
        check(f"deq_fp4 {part}", out, ref, True)
        x = rng.standard_normal((2, ref.shape[1])).astype(np.float32)
        y = np.empty((2, ref.shape[0]), np.float32)
        mm_fp4(wq, sc, R.E2M1, R.E8M0, x, y)
        check(f"mm_fp4 {part} M=2", y, x @ ref.T, False)
    # MXFP8 activation quantizer: bit-identical, including zero blocks, ties, fp8 subnormals and tiny / huge scales
    xs = [(rng.standard_normal((64, 4096)) * 10.0 ** rng.integers(-30, 30, (64, 1))).astype(np.float32)]
    t = rng.standard_normal((8, 4096)).astype(np.float32)
    t[0] = 0
    t[1, :32] = 0
    t[2] = np.ldexp(1.0, rng.integers(-9, 9, 4096)) * (1 + rng.integers(0, 16, 4096) / 16)  # halfway cases
    t[2, ::32] = 448.0
    t[3] = rng.standard_normal(4096) * 1e-38
    t[4] = rng.standard_normal(4096) * 1e-41
    t[5, ::32] = 448.0 * 2 ** 10
    t[5, 1::32] = 2.0 ** -7 * 1.5 * 2 ** 10
    xs.append(t)
    for i, xx in enumerate(xs):
        got = np.empty_like(xx)
        mxfp8_rows(xx, got)
        check(f"mxfp8_rows set {i}", got, R.mxfp8(xx), True)

    # GDP recurrence against a plain loop
    T, H, NH, K, V = 5, 3, 3, 16, 8
    q = rng.standard_normal((T, H, K)).astype(np.float32)
    kk = rng.standard_normal((T, H, NH, K)).astype(np.float32)
    kk /= np.linalg.norm(kk, axis=-1, keepdims=True)
    v = rng.standard_normal((T, H, NH, V)).astype(np.float32)
    al = rng.uniform(0.5, 1, (T, H)).astype(np.float32)
    be = rng.uniform(0, 1, (T, H, NH)).astype(np.float32)
    S0 = rng.standard_normal((H, V, K)).astype(np.float32)
    S1, o1 = S0.copy(), np.empty((T, H, V), np.float32)
    gdp_scan(S1, q, kk, v, al, be, o1)
    S2, o2 = S0.copy(), np.empty((T, H, V), np.float32)
    for t in range(T):
        S2 *= al[t][:, None, None]
        for j in range(NH):
            kj = kk[t, :, j]
            u = np.einsum("hvk,hk->hv", S2, kj)
            S2 += (be[t, :, j, None] * (v[t, :, j] - u))[:, :, None] * kj[:, None, :]
        o2[t] = np.einsum("hvk,hk->hv", S2, q[t])
    check("gdp_scan out", o1, o2, False)
    check("gdp_scan state", S1, S2, False)
    # speed: one decode token's worth of the big bf16 projection
    w = np.asarray(W.raw("output.weight"))
    x = rng.standard_normal((1, w.shape[1])).astype(np.float32)
    y = np.empty((1, w.shape[0]), np.float32)
    mm_bf16(w, x, y)
    t0 = time.perf_counter()
    for _ in range(5):
        mm_bf16(w, x, y)
    dt = (time.perf_counter() - t0) / 5
    print(f"output head (1.6 GB bf16) M=1: {dt * 1e3:.1f} ms = {w.nbytes / dt / 1e9:.1f} GB/s")
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if selftest(sys.argv[1]) else 1)
