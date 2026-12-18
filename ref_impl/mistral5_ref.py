"""NumPy reference forward pass for Mistral 5 Nano (mistralai/NemoChonk-Nano-95B-A7B-Preview), CPU only, text only.

Written from Mistral's own implementation (github.com/mistral/Mistral5-NemoChonk-Preview, folder
vllm/models/mistral/mistral_large5/nvidia: model.py, wide_residual.py, gdp.py, sparse_mqa.py, sparse_mqa_fp8_cache.py,
indexer.py, moe.py, mlp.py, mxfp4_routed_experts.py, mtp.py; params.json mapping in
vllm/transformers_utils/configs/mistral.py, _remap_mistral_large5_args). Reads the consolidated safetensors shards.

Speed: by default the numba kernels of mistral5_fast.py decode the stored weights on the fly (bf16, fp8 codes,
packed MXFP4), about 6 GB of dense weights are read into RAM at start, and the routed experts (48 GB) are read per
layer with parallel file reads. --no-fast is the plain NumPy path, the oracle for those kernels (memory-mapped,
float32 copies cached in RAM, about 20 GB).

The model (params.json): width 3072, 72 sublayers in hybrid_layer_pattern = 40 blocks of one mixer (M = GDP linear
attention, * = sparse MQA attention) and at most one feed-forward (- = dense, E = shortcut latent MoE).
  residual: 3 streams. A branch reads sum_s sigmoid(read_logit_s) * X_s, then RMSNorm; it writes
            X_s = X_s * (1 - 0.1 * sigmoid(-retention_logit_s)) + 2 * sigmoid(write_logit_s) * update.
  GDP:      gated DeltaProduct, 24 heads, keys 128, values 64, 3 Householder updates per token, causal conv (4) + silu on
            q/k/v, decay exp(-exp(A_log) * softplus(a + dt_bias)) once per token, q/k L2-normalized, output
            RMSNorm(o * silu(gate)) per head, then wo.
  attention: 16 query heads x 256, one K/V head of 256 (MQA), no position encoding, scale 1/16; past 2048 tokens an
            indexer (4 heads x 128) keeps the 2048 best-scoring earlier tokens per query (DSA).
  MoE:      routed branch reads the block input before the mixer writes (the "shortcut"); router sigmoid(x Wg) + bias
            picks 10 of 512 experts, weights = sigmoid scores renormalized x 3.16; x is projected 3072 -> 768, the experts
            run in that latent space (768 -> 4096, tanh-clamped squared ReLU, 4096 -> 768, MXFP4 weights), the sum is
            RMSNormed and projected back to 3072. Shared expert (3072 -> 4096 -> 3072, same activation) reads after the
            mixer. Both outputs are summed into one write.
  MTP:      one block (sparse MQA + shortcut latent MoE on a plain residual), reused for each of 3 drafts in vLLM;
            here only draft 1 (mtp(), --mtp).

Numerics: fp32, plus the quantization steps of the model's inference recipe (on by default; --no-quant turns them
off): projections stored with qscale_weight (attention wq/wk/wv/wo, indexer wq_b, shared experts, dense FFNs, MTP
input projection) are rounded to MXFP8 (fp8 e4m3, power-of-two scale per 32 inputs) and their inputs quantized the
same way per token; routed experts are MXFP4 x MXFP8 activations; the attention K/V cache is fp8 with a power-of-two
scale per 128 values (main model only); the indexer runs in fp8. GDP projections, the latent projections, the router
and the output head stay at full precision. --bf16 also rounds to bf16 where vLLM keeps bf16 tensors.
With quantization on, results depend on summation order (a different prefill split, or --no-fast): MXFP8 rounding
turns float32 noise into whole fp8 steps and router near-ties flip. Exact comparisons need --no-quant.

Usage (model folder: --model-dir or MODELATOR_M5_DIR):
  python mistral5_ref.py --chat "What is the capital of France?" --effort low --gen 16
  python mistral5_ref.py --text "The quick brown fox" --gen 8 --mtp
  python mistral5_ref.py --tokens 1,1784,3263 --dump out.npz --all-logits
  python mistral5_ref.py --text "..." --check-split 7        (prefill in two parts == one part)
  python mistral5_ref.py --text-file README.md --max-tokens 256 --ppl
"""
import argparse
import itertools
import json
import os
import queue
import struct
import sys
import threading
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

# numba's OpenMP threads must sleep when idle: spinning, they starve OpenBLAS and the kernels slow down ~20x
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
import numpy as np  # noqa: E402
import ml_dtypes  # noqa: E402
from threadpoolctl import ThreadpoolController

F32 = np.float32
BF16 = ml_dtypes.bfloat16
FP8 = ml_dtypes.float8_e4m3fn

try:  # numba kernels (optional): decode weights on the fly instead of converting them to float32
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import mistral5_fast as K5
except ImportError:
    K5 = None

_blas = ThreadpoolController()
QUANT = True     # model-recipe quantization (MXFP8 / MXFP4 / fp8 caches)
QUANT_ACT = True  # with QUANT: also the activation side (MXFP8 inputs, fp8 KV cache / indexer); off = weights only
BF16_ACT = False  # round to bf16 where vLLM stores bf16
FAST_Q = False    # mxfp8() through the numba kernel (bit-identical; set by Model when the kernels are on)


# ------------------------------------------------------------------ weights
class Weights:
    """Lazy reader of the consolidated safetensors shards (memory-mapped; preload() copies chosen tensors into RAM)."""

    DT = {"BF16": np.uint16, "F32": F32, "U8": np.uint8}

    def __init__(self, d):
        idx = json.load(open(os.path.join(d, "consolidated.safetensors.index.json"), encoding="utf-8"))["weight_map"]
        self.meta, self.maps, self.loaded = {}, {}, {}
        for fn in sorted(set(idx.values())):
            path = os.path.join(d, fn)
            with open(path, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                h = json.loads(f.read(n))
            h.pop("__metadata__", None)
            self.maps[fn] = (np.memmap(path, dtype=np.uint8, mode="r"), 8 + n)
            for k, v in h.items():
                self.meta[k] = (fn, v["dtype"], tuple(v["shape"]), v["data_offsets"])

    def __contains__(self, k):
        return k in self.meta

    def raw(self, name):
        if name in self.loaded:
            return self.loaded[name]
        fn, dt, shape, (a, b) = self.meta[name]
        mm, base = self.maps[fn]
        return mm[base + a: base + b].view(self.DT[dt]).reshape(shape)

    def preload(self, names, threads=16):
        """Reads these tensors into process memory with parallel file reads. Faulting them in through the map
        instead is slow when they are not in the OS file cache, and the OS can trim them again later."""
        def load(name):
            fn, dt, shape, (a, b) = self.meta[name]
            out = np.empty(b - a, np.uint8)
            with open(self.maps[fn][0].filename, "rb", buffering=0) as f:
                f.seek(self.maps[fn][1] + a)
                mv, got = memoryview(out), 0
                while got < out.size:
                    k = f.readinto(mv[got:])
                    if not k:
                        raise IOError(f"short read of {name}")
                    got += k
            return name, out.view(self.DT[dt]).reshape(shape)
        with ThreadPoolExecutor(threads) as pool:
            for name, arr in pool.map(load, sorted(names, key=lambda n: self.meta[n][3][1] - self.meta[n][3][0], reverse=True)):
                self.loaded[name] = arr
        return sum(self.loaded[n].nbytes for n in names)

    def f32(self, name, rows=None):
        """The tensor as float32 (optionally only rows a:b of the first axis)."""
        dt = self.meta[name][1]
        r = self.raw(name)
        if rows is not None:
            r = r[rows[0]:rows[1]]
        if dt == "BF16":
            return (np.asarray(r).astype(np.uint32) << 16).view(F32)
        return np.asarray(r, dtype=F32)


class ExpertStore:
    """Routed experts by explicit file reads. Each expert's four tensors (w1, its scales, w2, its scales) are one
    contiguous 3.3 MB block; a pool of threads reads the blocks a layer needs into reused buffers, ahead of the
    compute. Touching 48 GB of experts through the memory map instead costs a 4 KB page fault per page (slow, one at
    a time when the data is on disk) and grows the working set until the dense weights are trimmed out of it."""

    PARTS = ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale")

    def __init__(self, W, threads=16, window=48):
        self.W, self.window = W, window
        self.pool = ThreadPoolExecutor(threads)
        self.local = threading.local()
        self.free = queue.SimpleQueue()

    def _locate(self, pre):
        parts = [self.W.meta[pre + p] for p in self.PARTS]
        fn = parts[0][0]
        lo, hi = min(p[3][0] for p in parts), max(p[3][1] for p in parts)
        assert all(p[0] == fn for p in parts) and hi - lo == sum(p[3][1] - p[3][0] for p in parts), pre
        return fn, self.W.maps[fn][1] + lo, hi - lo, [(p[3][0] - lo, p[3][1] - lo, p[2]) for p in parts]

    def _read(self, pre):
        fn, off, n, views = self._locate(pre)
        try:
            buf = self.free.get_nowait()
        except queue.Empty:
            buf = np.empty(n, np.uint8)
        if buf.size < n:
            buf = np.empty(n, np.uint8)
        files = getattr(self.local, "files", None)
        if files is None:
            files = self.local.files = {}
        if fn not in files:
            files[fn] = open(os.path.join(os.path.dirname(self.W.maps[fn][0].filename), fn), "rb", buffering=0)
        f = files[fn]
        f.seek(off)
        mv, got = memoryview(buf)[:n], 0
        while got < n:
            k = f.readinto(mv[got:])
            if not k:
                raise IOError(f"short read in {fn} at {off + got}")
            got += k
        return buf, [buf[a:b].reshape(shape) for a, b, shape in views]

    def stream(self, prefix, experts):
        """Yields (e, (w1, w1_scale, w2, w2_scale)) for prefix + 'experts.<e>.' in order, reading up to `window`
        experts ahead. An expert's arrays are valid until the next one is requested."""
        it = iter(experts)
        pending = deque((e, self.pool.submit(self._read, f"{prefix}experts.{e}.")) for e in itertools.islice(it, self.window))
        while pending:
            e, fut = pending.popleft()
            buf, arrs = fut.result()
            yield e, arrs
            self.free.put(buf)
            for e2 in itertools.islice(it, 1):
                pending.append((e2, self.pool.submit(self._read, f"{prefix}experts.{e2}.")))


# ------------------------------------------------------------------ numerics
def bf16r(x):
    return np.asarray(x, F32).astype(BF16).astype(F32)


def act(x):
    """Where vLLM stores a bf16 tensor: rounds with --bf16, else unchanged."""
    return bf16r(x) if BF16_ACT else np.asarray(x, F32)


def fp8(x):
    """Round to float8 e4m3 (nearest even), saturating at +-448."""
    return np.clip(x, -448.0, 448.0).astype(FP8).astype(F32)


def pow2_up(x):
    """Smallest power of two >= x for x >= 0 (0 stays 0): the UE8M0 scales of the fp8 caches and the indexer."""
    b = np.ascontiguousarray(x, dtype=F32).view(np.uint32)
    return ((b + np.uint32(0x7FFFFF)) & np.uint32(0x7F800000)).view(F32)


_INV448 = F32(1.0 / 448.0)


def mxfp8(x):
    """Dynamic MXFP8 quantization of activations: blocks of 32 along the last axis, E8M0 scale = 2^ceil(log2(amax /
    448)) as wide_residual._rms_norm_store computes it; returns the dequantized values."""
    if not (QUANT and QUANT_ACT):
        return x
    sh = x.shape
    if FAST_Q:
        y = np.ascontiguousarray(act(x), F32).reshape(-1, sh[-1])
        out = np.empty_like(y)
        K5.mxfp8_rows(y, out)
        return out.reshape(sh)
    y = act(x).reshape(-1, sh[-1] // 32, 32)
    amax = (np.max(np.abs(y), axis=-1) * _INV448).astype(F32)
    bits = amax.view(np.int32)
    e = (bits >> 23) & 0xFF
    m = bits & 0x7FFFFF
    e8 = np.minimum(e + ((m != 0) & ((e != 0) | (m > 0x400000))), 254).astype(np.int32)
    inv = np.where(e8 == 0, 0, (254 - e8) << 23).astype(np.int32).view(F32)
    scale = (e8 << 23).astype(np.int32).view(F32)
    return (fp8(y * inv[..., None]) * scale[..., None]).reshape(sh)


def fp8_groups(x, g=128):
    """fp8 with one power-of-two scale (pow2_up(amax / 448)) per g values (KV cache, indexer); dequantized."""
    sh = x.shape
    y = x.reshape(-1, sh[-1] // g, g)
    s = pow2_up((np.max(np.abs(y), axis=-1) / F32(448.0)).astype(F32))
    inv = np.where(s == 0, F32(0), F32(1) / np.where(s == 0, F32(1), s))
    return (fp8(y * inv[..., None]) * s[..., None]).reshape(sh)


E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], F32)
E8M0 = np.append(np.ldexp(1.0, np.arange(255) - 127).astype(F32), F32(np.nan))  # E8M0 code -> 2^(e - 127); 255 = NaN
FP8_LUT = np.arange(256, dtype=np.uint8).view(FP8).astype(F32)  # fp8 e4m3 code -> value
_LUT = np.stack([E2M1[np.arange(256) & 15], E2M1[np.arange(256) >> 4]], axis=1)  # even element in the low nibble


def mxfp4(wq, sc):
    """Packed MXFP4 rows (uint8 [N, K/2], two E2M1 codes per byte) with E8M0 scales [N, K/32] -> float32 [N, K]."""
    n = wq.shape[0]
    w = np.take(_LUT, np.asarray(wq), axis=0).reshape(n, -1, 32)
    s = E8M0[np.asarray(sc)]
    return (w * s[..., None]).reshape(n, -1)


def sigmoid(x):
    return F32(1) / (F32(1) + np.exp(-x))


def silu(x):
    return x * sigmoid(x)


def softplus(x):
    return np.where(x > 20, x, np.log1p(np.exp(np.minimum(x, 20)))).astype(F32)


def rms(x, w, eps):
    x = act(x)
    return act(x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + F32(eps)) * w)


def layer_norm(x, w, b, eps):
    mu = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mu) ** 2, axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(var + F32(eps)) * w + b


def clamped_relu2(x, c, round_mid=True):
    """relu(c tanh(x / c))^2. Routed experts (moe.clamped_relu2) round the clamped value to the input dtype before the
    ReLU; the dense FFN and shared experts (mlp._clamped_relu2_kernel) compute it in fp32 and round once."""
    y = F32(c) * np.tanh(x / F32(c))
    if round_mid:
        y = act(y)
    return act(np.square(np.maximum(y, 0)))


def l2n(x, eps=1e-6):
    return x / np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + F32(eps))


# ------------------------------------------------------------------ model
class Model:
    # From this many input rows the fast path decodes weight chunks to float32 for BLAS; below it the fused kernels
    # win (measured: up to 128 rows they take 0.5-0.8x the time of BLAS, which also wastes ~5 ms waking its threads)
    BLAS_ROWS = 192

    def __init__(self, d, threads=8, cache=True, fast=True):
        self.dir = d
        self.fast = fast and K5 is not None
        global FAST_Q
        FAST_Q = self.fast
        self.cache_dir = os.environ.get("MODELATOR_M5_CACHE") or os.path.join(d, "ref_cache")
        self._codes = {}
        self.p = json.load(open(os.path.join(d, "params.json"), encoding="utf-8"))
        self.W = Weights(d)
        self.experts = ExpertStore(self.W)
        p = self.p
        self.D = p["dim"]
        self.eps = p["norm_eps"]
        self.vocab = p["vocab_size"]
        g = p["gdp"]
        self.gh, self.gk, self.gv, self.nh = g["n_qk_heads"], g["qk_head_dim"], g["v_head_dim"], g["num_householder"]
        self.conv_k = g["conv_kernel_size"]
        self.nq, self.hd = p["n_heads"], p["head_dim"]
        m = p["moe"]
        self.topk, self.rscale, self.nexp = m["num_experts_per_tok"], m["routed_scale"], m["num_experts"]
        self.clamp = p["squared_relu_tanh_clamp_scale"]
        wr = p["residual"]["wide_residual"]
        self.ns, self.max_forget = wr["num_residuals"], wr["retention"]["max_forget"]
        dsa = p["dsa"]
        self.idx_topk, self.idx_heads, self.idx_dim, self.idx_eps = dsa["topk"], dsa["n_heads"], dsa["head_dim"], dsa["norm_eps"]
        self.kv_fp8 = dsa["fp8_kv_cache"]
        self.mtp_kv_fp8 = p["mtp"]["dsa"]["fp8_kv_cache"]
        self.mtp_depth = p["mtp"]["depth"]
        self.blocks = self._blocks(p["hybrid_layer_pattern"])
        if self.fast:
            t0 = time.time()
            names = [n for n in self.W.meta if n.startswith(("layers.", "mtp_", "output.", "norm.", "wide_residual"))
                     and ".experts." not in n
                     and not (QUANT and n.endswith(".weight") and n[:-7] + ".qscale_weight" in self.W.meta)]
            gb = self.W.preload(names) / 1e9
            print(f"loaded {gb:.1f} GB of dense weights in {time.time() - t0:.1f} s", file=sys.stderr, flush=True)
        self.pool = ThreadPoolExecutor(threads)
        self._small = {}
        self._mats = {} if cache else None
        self.prof = defaultdict(float)

    @contextmanager
    def timed(self, part):
        t0 = time.perf_counter()
        yield
        self.prof[part] += time.perf_counter() - t0

    def profile(self, reset=True):
        s = "  ".join(f"{k} {v:.2f}s" for k, v in sorted(self.prof.items(), key=lambda kv: -kv[1]))
        if reset:
            self.prof.clear()
        return s

    def _blocks(self, pattern):
        """[(mixer 'gdp'|'attn', mixer tensor prefix, ffn 'none'|'dense'|'moe', ffn tensor prefix)] per block."""
        blocks = []
        for i, ch in enumerate(pattern):
            if ch in "M*":
                blocks.append(["gdp" if ch == "M" else "attn", f"layers.{i}.", "none", None])
            else:
                own = f"layers.{i}."
                pre = own if f"{own}ffn_norm.weight" in self.W else blocks[-1][1]  # E is stored with its mixer
                blocks[-1][2:] = ["dense" if ch == "-" else "moe", pre]
        return [tuple(b) for b in blocks]

    def small(self, name):
        if name not in self._small:
            self._small[name] = self.W.f32(name)
        return self._small[name]

    def mat(self, name, mxfp8_weight=False):
        """A projection's weight as float32 (rounded to MXFP8 for the qscale_weight ones); kept in RAM if caching
        (~20 GB for the text model), else converted on every use."""
        key = (name, mxfp8_weight)
        w = self._mats.get(key) if self._mats is not None else None
        if w is None:
            w = self.W.f32(name + ".weight")
            if mxfp8_weight:
                n, k = w.shape
                qs = self.small(name + ".qscale_weight")[..., None]
                w = (fp8(w.reshape(n, k // 32, 32) / qs) * qs).reshape(n, k)
            if self._mats is not None:
                self._mats[key] = w
        return w

    def fp8_codes(self, name):
        """fp8 e4m3 codes of an MXFP8 weight (W / qscale_weight, rounded as in mat()) and its scales. Computed once
        and kept in cache_dir (1.2 GB for the whole model), memory-mapped after that."""
        if name not in self._codes:
            qs = np.ascontiguousarray(self.small(name + ".qscale_weight"))
            path = os.path.join(self.cache_dir, name + ".e4m3.npy")
            if not os.path.exists(path):
                os.makedirs(self.cache_dir, exist_ok=True)
                w = self.W.f32(name + ".weight")
                n, k = w.shape
                c = np.clip(w.reshape(n, k // 32, 32) / qs[..., None], -448.0, 448.0).astype(FP8).view(np.uint8)
                tmp = path[:-4] + ".tmp.npy"
                np.save(tmp, c.reshape(n, k))
                os.replace(tmp, path)
            self._codes[name] = (np.load(path), qs)
        return self._codes[name]

    def _run(self, x, shape, fused, deq):
        """x @ W.T with a fast-path weight [n, k]: fused decode-and-dot for a few rows of x, else BLAS on decoded
        float32 chunks of W."""
        n, k = shape
        x = np.ascontiguousarray(x, F32)
        out = np.empty((x.shape[0], n), F32)
        if x.shape[0] < self.BLAS_ROWS:
            fused(x, out)
            return out
        rows = min(n, max(256, (24 << 20) // (4 * k)))  # ~2000 rows: one wide sgemm runs at a fraction of the speed here
        buf = np.empty((rows, k), F32)
        for r0 in range(0, n, rows):
            r1 = min(n, r0 + rows)
            deq(r0, r1, buf)
            out[:, r0:r1] = x @ buf[:r1 - r0].T
        return out

    def matmul(self, x, name):
        """x @ W.T in float32 for a bf16 weight (name without .weight)."""
        if not self.fast:
            return x @ self.mat(name).T
        w = np.asarray(self.W.raw(name + ".weight"))
        return self._run(x, w.shape, lambda xx, out: K5.mm_bf16(w, xx, out),
                         lambda r0, r1, buf: K5.deq_bf16(w, r0, r1, buf))

    def lin(self, x, name):
        """x @ W.T for a full-precision projection (name without .weight)."""
        return act(self.matmul(x, name))

    def qlin(self, x, name):
        """x @ W.T for a projection with qscale_weight: MXFP8 weights and activations (full precision with --no-quant)."""
        xq = mxfp8(x)
        if not self.fast:
            return act(xq @ self.mat(name, QUANT).T)
        if not QUANT:
            return act(self.matmul(xq, name))
        codes, qs = self.fp8_codes(name)
        return act(self._run(xq, codes.shape, lambda xx, out: K5.mm_fp8(codes, qs, FP8_LUT, xx, out),
                             lambda r0, r1, buf: K5.deq_fp8(codes, qs, FP8_LUT, r0, r1, buf)))

    def fp4mm(self, x, wq, sc):
        """x @ W.T for a packed MXFP4 expert matrix."""
        if not self.fast:
            return x @ mxfp4(wq, sc).T
        wq, sc = np.asarray(wq), np.asarray(sc)
        return self._run(x, (wq.shape[0], wq.shape[1] * 2), lambda xx, out: K5.mm_fp4(wq, sc, E2M1, E8M0, xx, out),
                         lambda r0, r1, buf: K5.deq_fp4(wq, sc, E2M1, E8M0, r0, r1, buf))

    # ---------------------------------------------------------- wide residual
    def wread(self, streams, logit_name, norm_name):
        f = sigmoid(self.small(logit_name))
        if BF16_ACT:
            f = bf16r(f)
        mix = np.einsum("s,tsd->td", f, streams)
        return rms(mix, self.small(norm_name), self.eps)

    def wwrite(self, streams, pre, update, round_update=True):
        """round_update=False for the MoE write: the fused kernel sums the routed and shared outputs in fp32."""
        write = F32(2) * sigmoid(self.small(pre + "writer.write_logit"))
        ret = F32(1) - F32(self.max_forget) * sigmoid(-self.small(pre + "writer.discount.retention_logit"))
        upd = act(update) if round_update else np.asarray(update, F32)
        return act(streams * ret[None, :, None] + upd[:, None, :] * write[None, :, None])

    # ---------------------------------------------------------- GDP
    def gdp(self, x, pre, st):
        T = x.shape[0]
        H, K, V, NH = self.gh, self.gk, self.gv, self.nh
        q = self.lin(x, pre + "attention.wq")
        k = self.lin(x, pre + "attention.wk")
        v = self.lin(x, pre + "attention.wv")
        gate = self.lin(x, pre + "attention.wo_gate")
        a = self.lin(x, pre + "attention.w_decay")
        b = self.lin(x, pre + "attention.w_beta")
        mixed = np.concatenate([q, k, v], axis=1)
        cw = np.concatenate([self.small(pre + f"attention.{n}_conv1d.weight") for n in "qkv"], axis=0)  # [C, 4]
        xin = np.concatenate([st["conv"], mixed], axis=0)
        conv = sum(cw[:, j][None, :] * xin[j: j + T] for j in range(self.conv_k))
        st["conv"] = xin[-(self.conv_k - 1):].copy()
        conv = act(silu(conv))
        qh = l2n(conv[:, :H * K].reshape(T, H, K)) * F32(K ** -0.5)
        kh = l2n(conv[:, H * K: H * K * (1 + NH)].reshape(T, H, NH, K))
        vh = conv[:, H * K * (1 + NH):].reshape(T, H, NH, V)
        g = -np.exp(self.small(pre + "attention.decay.A_log")) * softplus(a + self.small(pre + "attention.decay.dt_bias"))
        alpha = np.exp(g)                                        # [T, H]
        beta = sigmoid(b).reshape(T, H, NH)
        S = st["S"]                                              # [H, V, K]
        o = np.empty((T, H, V), F32)
        if self.fast:
            c = lambda a: np.ascontiguousarray(a, F32)
            K5.gdp_scan(S, c(qh), c(kh), c(vh), c(alpha), c(beta), o)
        for t in range(T if not self.fast else 0):
            S *= alpha[t][:, None, None]
            for j in range(NH):
                kj = kh[t, :, j]
                u = np.einsum("hvk,hk->hv", S, kj)
                S += (beta[t, :, j, None] * (vh[t, :, j] - u))[:, :, None] * kj[:, None, :]
            o[t] = np.einsum("hvk,hk->hv", S, qh[t])
        o = act(o)
        y = o * silu(gate.reshape(T, H, V))                       # RMSNormGated, norm_before_gate=False, group = V
        y = y / np.sqrt(np.mean(y * y, axis=-1, keepdims=True) + F32(self.eps))
        y = act(y.reshape(T, H * V) * self.small(pre + "attention.o_norm.weight"))
        return self.lin(y, pre + "attention.wo")

    # ---------------------------------------------------------- sparse MQA attention
    def attn(self, x, pre, st, kv_fp8):
        T = x.shape[0]
        xq = x  # wq / wk / wv are one merged MXFP8 projection: same quantized input
        q = self.qlin(xq, pre + "attention.wq").reshape(T, self.nq, self.hd)
        k = self.qlin(xq, pre + "attention.wk")
        v = self.qlin(xq, pre + "attention.wv")
        if QUANT and QUANT_ACT and kv_fp8:
            k, v = fp8_groups(k), fp8_groups(v)
        st["K"] = np.concatenate([st["K"], k]) if st["K"] is not None else k
        st["V"] = np.concatenate([st["V"], v]) if st["V"] is not None else v
        p0 = st["K"].shape[0] - T
        ik = self.indexer_keys(x, pre)
        st["IK"] = np.concatenate([st["IK"], ik]) if st["IK"] is not None else ik
        ctx = st["K"].shape[0]
        out = np.empty((T, self.nq, self.hd), F32)
        scale = F32(self.hd ** -0.5)
        for c0 in range(0, T, 128):
            c1 = min(T, c0 + 128)
            pos = np.arange(p0 + c0, p0 + c1)
            allowed = np.arange(ctx)[None, :] <= pos[:, None]               # causal
            if ctx > self.idx_topk:
                allowed &= self.indexer_select(x[c0:c1], pre, st["IK"], pos)
            s = np.einsum("thd,sd->hts", q[c0:c1], st["K"]) * scale
            s = np.where(allowed[None], s, -np.inf)
            s = np.exp(s - s.max(-1, keepdims=True))
            s /= s.sum(-1, keepdims=True)
            out[c0:c1] = np.einsum("hts,sd->thd", s, st["V"])
        return self.qlin(act(out.reshape(T, -1)), pre + "attention.wo")

    def indexer_keys(self, x, pre):
        p = pre + "attention.indexer."
        k = self.matmul(x, p + "wk")
        k = layer_norm(act(k), self.small(p + "k_norm.weight"), self.small(p + "k_norm.bias"), self.idx_eps)
        return fp8_groups(act(k)) if QUANT and QUANT_ACT else act(k)

    def indexer_select(self, x, pre, ik, pos):
        """DSA indexer: per query, the top-k earlier tokens by sum_h w_h relu(q_h . k_s) (indexer.py)."""
        p = pre + "attention.indexer."
        n = x.shape[0]
        qin = layer_norm(x, self.small(p + "q_input_norm.weight"), self.small(p + "q_input_norm.bias"), self.idx_eps)
        q = self.qlin(act(qin), p + "wq_b").reshape(n, self.idx_heads, self.idx_dim)
        if QUANT and QUANT_ACT:
            q = fp8_groups(q)
        w = act(self.matmul(x, p + "weights_proj")) * F32(self.idx_dim ** -0.5 * self.idx_heads ** -0.5)
        logits = np.einsum("th,ths->ts", w, np.maximum(np.einsum("thd,sd->ths", q, ik), 0))
        logits = np.where(np.arange(ik.shape[0])[None, :] <= pos[:, None], logits, -np.inf)
        keep = np.zeros(logits.shape, bool)
        top = np.argpartition(-logits, self.idx_topk - 1, axis=1)[:, :self.idx_topk]
        np.put_along_axis(keep, top, True, axis=1)
        return keep

    # ---------------------------------------------------------- feed-forwards
    def dense_ffn(self, x, pre):
        h = clamped_relu2(self.qlin(x, pre + "ffn.ffn.w1"), self.clamp, round_mid=False)
        return self.qlin(h, pre + "ffn.ffn.w2")

    def moe(self, shortcut, ffn_in, pre):
        T = shortcut.shape[0]
        t0 = time.perf_counter()
        logits = self.matmul(shortcut, pre + "gate")                  # fp32 router
        scores = sigmoid(logits)
        keys = scores + self.small(pre + "router_biases")[None]               # bias in score space
        ids = np.argsort(-keys, axis=1, kind="stable")[:, :self.topk]
        w = np.take_along_axis(scores, ids, axis=1)
        w = w / w.sum(1, keepdims=True) * F32(self.rscale)
        lat = self.lin(shortcut, pre + "routed_expert_down_proj")      # [T, 768]
        lat_q = mxfp8(lat)
        W = self.W
        t1 = time.perf_counter()
        self.prof["moe-dense"] += t1 - t0

        def run(e, w1, s1, w2, s2):
            rows, slots = np.nonzero(ids == e)
            h = act(self.fp4mm(lat_q[rows], w1, s1))                     # 768 -> 4096
            h = mxfp8(clamped_relu2(h, self.clamp))
            return rows, w[rows, slots][:, None] * self.fp4mm(h, w2, s2)  # 4096 -> 768

        def run_mapped(e):
            e1 = f"{pre}experts.{e}."
            return run(e, *(W.raw(e1 + part) for part in ExpertStore.PARTS))

        routed = np.zeros((T, lat.shape[1]), F32)
        experts = sorted(set(ids.ravel().tolist()))
        if self.fast:  # experts arrive by parallel reads; the kernels are parallel inside, so one expert at a time
            tw = time.perf_counter()
            for e, arrs in self.experts.stream(pre, experts):
                tc = time.perf_counter()
                self.prof["expert-read-wait"] += tc - tw
                rows, o = run(e, *arrs)
                routed[rows] += o
                tw = time.perf_counter()
                self.prof["expert-compute"] += tw - tc
        else:
            with _blas.limit(limits=1, user_api="blas"):  # threads over experts, not inside each small matmul
                for rows, o in self.pool.map(run_mapped, experts):
                    routed[rows] += o
        t2 = time.perf_counter()
        if not self.fast:
            self.prof["experts"] += t2 - t1
        routed = rms(act(routed), self.small(pre + "routed_expert_norm.weight"), self.eps)
        routed = self.lin(routed, pre + "routed_expert_up_proj")
        h = clamped_relu2(self.qlin(ffn_in, pre + "shared_experts.w1"), self.clamp, round_mid=False)
        shared = self.qlin(h, pre + "shared_experts.w2")
        self.prof["moe-dense"] += time.perf_counter() - t2
        return routed + shared, ids

    # ---------------------------------------------------------- main model
    def new_state(self):
        st = {"pos": 0, "blocks": [], "mtp": {"K": None, "V": None, "IK": None}, "mtp_pos": 0}
        C = self.gh * self.gk * (1 + self.nh) + self.gh * self.gv * self.nh
        for mixer, _, _, _ in self.blocks:
            if mixer == "gdp":
                st["blocks"].append({"conv": np.zeros((self.conv_k - 1, C), F32),
                                     "S": np.zeros((self.gh, self.gv, self.gk), F32)})
            else:
                st["blocks"].append({"K": None, "V": None, "IK": None})
        return st

    def embed(self, toks):
        e = self.W.raw("tok_embeddings.weight")
        return (np.asarray(e[np.asarray(toks)]).astype(np.uint32) << 16).view(F32)

    def forward(self, toks, st, verbose=False, routes=None):
        """Feeds toks after the state; returns the final hidden states [T, 3072] (after the readout RMSNorm)."""
        T = len(toks)
        streams = np.repeat(act(self.embed(toks))[:, None, :], self.ns, axis=1)
        for bi, (mixer, mp, ffn, fp) in enumerate(self.blocks):
            t0 = time.time()
            bst = st["blocks"][bi]
            x = self.wread(streams, mp + "attention_connection.reader.read_logit", mp + "attention_norm.weight")
            if ffn == "moe":
                sc = self.wread(streams, fp + "shortcut_moe_reader.read_logit", fp + "shortcut_moe_pre_norm.weight")
            with self.timed(mixer):
                out = self.gdp(x, mp, bst) if mixer == "gdp" else self.attn(x, mp, bst, self.kv_fp8)
            streams = self.wwrite(streams, mp + "attention_connection.", out)
            if ffn != "none":
                fin = self.wread(streams, fp + "ffn_connection.reader.read_logit", fp + "ffn_norm.weight")
                if ffn == "moe":
                    upd, ids = self.moe(sc, fin, fp)  # timed inside
                    if routes is not None:
                        routes.append(ids)
                else:
                    with self.timed("dense"):
                        upd = self.dense_ffn(fin, fp)
                streams = self.wwrite(streams, fp + "ffn_connection.", upd, round_update=(ffn != "moe"))
            if verbose:
                print(f"  block {bi:2d} {mixer:4s}+{ffn:5s} {time.time() - t0:6.1f} s", file=sys.stderr, flush=True)
        st["pos"] += T
        return self.wread(streams, "wide_residual_readout.read_logit", "norm.weight")

    def logits(self, h, chunk=32768):
        """fp32 output head (unemb_logits_in_fp32)."""
        with self.timed("head"):
            if self.fast or self._mats is not None:
                return self.matmul(h, "output")
            out = np.empty((h.shape[0], self.vocab), F32)
            for r0 in range(0, self.vocab, chunk):
                out[:, r0: r0 + chunk] = h @ self.W.f32("output.weight", (r0, r0 + chunk)).T
            return out

    # ---------------------------------------------------------- MTP head (mtp.py)
    def mtp(self, next_toks, h, st):
        """One MTP step for positions whose next token is known: input [norm_e(embed(next)), norm_h(h)] -> hidden.
        Its sparse MQA attention keeps its own cache in st['mtp']."""
        e = rms(act(self.embed(next_toks)), self.small("mtp_norm_e.weight"), self.eps)
        hh = rms(h, self.small("mtp_norm_h.weight"), self.eps)
        x = self.qlin(np.concatenate([e, hh], axis=1), "mtp_linear")
        p = "mtp_layers.0."
        resid = x
        normed = rms(x, self.small(p + "attention_norm.weight"), self.eps)
        a = self.attn(normed, p, st["mtp"], self.mtp_kv_fp8)
        resid = act(resid + a)
        normed_ffn = rms(resid, self.small(p + "ffn_norm.weight"), self.eps)
        routed_in = rms(x, self.small(p + "shortcut_moe_pre_norm.weight"), self.eps)  # residual before attention
        ffn_out, _ = self.moe(routed_in, normed_ffn, p)
        st["mtp_pos"] += len(next_toks)
        return rms(act(ffn_out + resid), self.small("mtp_norm.weight"), self.eps)


# ------------------------------------------------------------------ CLI
def tokenizer(d):
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    return MistralTokenizer.from_file(os.path.join(d, "tekken.json"))


def decode(tok, ids):
    from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
    return tok.instruct_tokenizer.tokenizer.decode(list(ids), special_token_policy=SpecialTokenPolicy.KEEP)


def main():
    global QUANT, QUANT_ACT, BF16_ACT
    for stream in (sys.stdout, sys.stderr):  # token text can be any Unicode; a cp1252 console must not crash the run
        stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model-dir", default=os.environ.get("MODELATOR_M5_DIR"),
                    help="folder with params.json, tekken.json and the consolidated shards (or MODELATOR_M5_DIR)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--tokens", help="comma-separated token ids")
    src.add_argument("--text", help="raw text (BOS is prepended)")
    src.add_argument("--text-file", help="raw text from a UTF-8 file (BOS is prepended)")
    src.add_argument("--chat", help="one user message, in the model's chat format")
    ap.add_argument("--system", default=None, help="system prompt for --chat")
    ap.add_argument("--effort", default="low", choices=["low", "high", "max"], help="reasoning effort for --chat")
    ap.add_argument("--gen", type=int, default=0, help="greedy tokens to generate after the prompt")
    ap.add_argument("--mtp", action="store_true", help="teacher-forced MTP drafts over the whole sequence")
    ap.add_argument("--check-split", type=int, default=0, help="also prefill in two parts (first N tokens, rest)")
    ap.add_argument("--dump", default=None, help="save tokens, hidden states and logits to this .npz")
    ap.add_argument("--all-logits", action="store_true", help="logits for every position (default: the last)")
    ap.add_argument("--ppl", action="store_true", help="perplexity of the prompt (implies --all-logits)")
    ap.add_argument("--max-tokens", type=int, default=0, help="cut --text / --text-file to this many tokens")
    ap.add_argument("--no-quant", action="store_true", help="no MXFP8 / fp8 rounding (weights MXFP4 as stored)")
    ap.add_argument("--weights-only-quant", action="store_true", help="MXFP8 weights rounded, activations, KV cache and "
                    "indexer unquantized (what an engine computes with its activation quantization off)")
    ap.add_argument("--bf16", action="store_true", help="round to bf16 where vLLM keeps bf16 tensors")
    ap.add_argument("--threads", type=int, default=8, help="threads for the routed experts (--no-fast; the kernels use all cores)")
    ap.add_argument("--no-fast", action="store_true", help="plain NumPy instead of the numba kernels (the oracle)")
    ap.add_argument("--no-cache", action="store_true", help="--no-fast: convert weights on every use instead of keeping ~20 GB "
                    "of float32 copies in RAM")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    if not a.model_dir:
        ap.error("give --model-dir or set MODELATOR_M5_DIR")
    QUANT, BF16_ACT = not a.no_quant, a.bf16
    QUANT_ACT = not a.weights_only_quant

    tok = tokenizer(a.model_dir)
    if a.tokens:
        ids = [int(t) for t in a.tokens.split(",")]
    elif a.text or a.text_file:
        text = a.text if a.text else open(a.text_file, encoding="utf-8").read()
        ids = [tok.instruct_tokenizer.tokenizer.bos_id] + tok.instruct_tokenizer.tokenizer.encode(text, bos=False, eos=False)
        if a.max_tokens:
            ids = ids[:a.max_tokens]
    else:
        from mistral_common.protocol.instruct.request import ChatCompletionRequest
        from mistral_common.protocol.instruct.messages import SystemMessage, UserMessage
        msgs = ([SystemMessage(content=a.system)] if a.system else []) + [UserMessage(content=a.chat)]
        ids = tok.encode_chat_completion(ChatCompletionRequest(messages=msgs, reasoning_effort=a.effort)).tokens
    print(f"prompt: {len(ids)} tokens: {decode(tok, ids)!r}", file=sys.stderr, flush=True)

    m = Model(a.model_dir, a.threads, cache=not a.no_cache, fast=not a.no_fast)
    print(f"kernels: {'numba' if m.fast else 'NumPy'}", file=sys.stderr, flush=True)
    st = m.new_state()
    t0 = time.time()
    routes = []
    h = m.forward(ids, st, a.verbose, routes)
    a.all_logits |= a.ppl
    lg = m.logits(h if a.all_logits else h[-1:])
    if a.ppl:
        z = lg[:-1].astype(np.float64)
        z -= z.max(1, keepdims=True)
        nll = np.log(np.exp(z).sum(1)) - z[np.arange(len(ids) - 1), ids[1:]]
        top1 = float(np.mean(lg[:-1].argmax(1) == np.array(ids[1:])))
        print(f"prompt perplexity {np.exp(nll.mean()):.3f} (mean NLL {nll.mean():.4f} over {len(nll)} tokens, "
              f"top-1 {top1:.1%})", flush=True)
    print(f"prefill {len(ids)} tokens: {time.time() - t0:.1f} s ({m.profile()})", file=sys.stderr, flush=True)
    seq, hs, last = list(ids), [h], lg[-1]
    eos = tok.instruct_tokenizer.tokenizer.eos_id
    for i in range(a.gen):
        nxt = int(np.argmax(last))
        seq.append(nxt)
        print(f"gen {i}: {nxt} {decode(tok, [nxt])!r}", file=sys.stderr, flush=True)
        if nxt == eos:
            break
        t1 = time.time()
        hn = m.forward([nxt], st)
        hs.append(hn)
        last = m.logits(hn)[0]
        if a.all_logits:
            lg = np.concatenate([lg, last[None]])
        print(f"  step {time.time() - t1:.2f} s ({m.profile()})", file=sys.stderr, flush=True)
    H = np.concatenate(hs)
    if a.gen:
        print("output:", repr(decode(tok, seq[len(ids):])), flush=True)
    top = np.argsort(-last)[:5]
    print("last position top 5:", [(int(t), decode(tok, [t]), float(last[t])) for t in top], flush=True)

    out = {"tokens": np.array(seq), "hidden": H, "logits": lg}
    if a.check_split:
        n = a.check_split
        st2 = m.new_state()
        m.forward(ids[:n], st2)
        h2 = m.forward(ids[n:], st2)
        d = np.abs(h2 - h[n:]).max()
        l2 = m.logits(h2[-1:])[0]
        l1 = m.logits(h[-1:])[0]
        print(f"split prefill at {n}: max |hidden diff| {d:.3g}, max |logit diff| {np.abs(l2 - l1).max():.3g}, "
              f"argmax {int(np.argmax(l1))} vs {int(np.argmax(l2))}", flush=True)
    if a.mtp:
        # draft for position t+2 from (token t+1, hidden t), over every position with a known next token
        n = len(seq) - 1
        mh = m.mtp(np.array(seq[1:n + 1]), H[:n], st)
        ml = m.logits(mh)
        draft = ml.argmax(1)
        greedy = np.concatenate([m.logits(H[1:n]).argmax(1), [-1]]) if n > 1 else np.array([-1])
        hits = [(draft[t] == seq[t + 2]) for t in range(n - 1)]
        agree = [(draft[t] == greedy[t]) for t in range(n - 1)]
        print(f"MTP draft 1 over {n - 1} positions: matches the next token {np.mean(hits):.1%}, "
              f"matches the model's own greedy prediction {np.mean(agree):.1%}", flush=True)
        out["mtp_logits_argmax"] = draft
    if a.dump:
        np.savez_compressed(a.dump, **out)
        print("saved", a.dump, file=sys.stderr)


if __name__ == "__main__":
    main()
