"""NumPy fp32 reference of the Qwen4 vision encoder (mmproj GGUF, projector qwen3vl_merger), CPU only.

Written from transformers' Qwen3-VL vision tower, independently of src/vision.cu: it works on the patch grid in
natural (row, column) order and moves to the merger's 2 x 2 group order only before the merger.

  python ref_impl/vision_ref.py IMAGE [--mmproj FILE] [--max-tokens N] [--dll build/modelator.dll] [--dev 1]

With --dll it also runs the CUDA encoder (mdl_vision_create / mdl_vision_encode) on the same pixels and prints how
far apart the two are.
"""
import argparse, ctypes, os, sys, time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "server"))
import gguf_info  # noqa: E402
import vision_prep  # noqa: E402
import settings as cfg  # noqa: E402


def load(path):
    ver, kv, tensors, ds = gguf_info.read(path)
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    W = {}
    for name, dims, t, off in tensors:
        n = int(np.prod(dims))
        b = raw[ds + off: ds + off + gguf_info.nbytes(dims, t)]
        if t == 0:
            a = np.frombuffer(b, dtype=np.float32, count=n)
        elif t == 1:
            a = np.frombuffer(b, dtype=np.float16, count=n).astype(np.float32)
        elif t == 30:
            a = (np.frombuffer(b, dtype=np.uint16, count=n).astype(np.uint32) << 16).view(np.float32)
        else:
            raise SystemExit(f"{name}: type {t} not supported")
        W[name] = a.reshape(list(reversed(dims))).astype(np.float32)  # PyTorch order
    return kv, W


def layer_norm(x, w, b, eps):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * w + b


def gelu_tanh(x):
    return 0.5 * x * (1.0 + np.tanh(0.7978845608028654 * (x + 0.044715 * x ** 3)))


def gelu_erf(x):
    from math import erf
    return 0.5 * x * (1.0 + np.vectorize(erf, otypes=[np.float32])(x / np.sqrt(2.0)).astype(np.float32))


def encode(kv, W, rgb):
    H, Wd, _ = rgb.shape
    P, G = 16, 48
    gh, gw = H // P, Wd // P
    N = gh * gw
    eps = float(kv.get("clip.vision.attention.layer_norm_epsilon", 1e-6))
    nl = int(kv["clip.vision.block_count"])
    # rgb: H x W x 3 bytes, or floats already normalized (llama.cpp's llama-mtmd-debug test patterns)
    px = rgb if rgb.dtype == np.float32 else (rgb.astype(np.float32) / 255.0 - 0.5) / 0.5  # H, W, 3
    pt = px.reshape(gh, P, gw, P, 3).transpose(0, 2, 4, 1, 3).reshape(N, 3 * P * P)  # patch: (c, kh, kw)
    wp = (W["v.patch_embd.weight"] + W["v.patch_embd.weight.1"]).reshape(1152, -1)
    x = pt @ wp.T + W["v.patch_embd.bias"]
    # position grid, bilinear with align corners (transformers' fast_pos_embed_interpolate)
    grid = W["v.position_embd.weight"].reshape(G, G, 1152)
    hi = np.linspace(0, G - 1, gh, dtype=np.float32)
    wi = np.linspace(0, G - 1, gw, dtype=np.float32)
    h0, w0 = hi.astype(int), wi.astype(int)
    h1, w1 = np.minimum(h0 + 1, G - 1), np.minimum(w0 + 1, G - 1)
    dh, dw = (hi - h0)[:, None, None], (wi - w0)[None, :, None]
    pos = ((1 - dh) * (1 - dw) * grid[h0][:, w0] + (1 - dh) * dw * grid[h0][:, w1] +
           dh * (1 - dw) * grid[h1][:, w0] + dh * dw * grid[h1][:, w1])
    x = x + pos.reshape(N, 1152)
    rows = np.repeat(np.arange(gh), gw)
    cols = np.tile(np.arange(gw), gh)
    inv = 10000.0 ** (-np.arange(0, 36, 2, dtype=np.float32) / 36.0)
    ang = np.concatenate([rows[:, None] * inv, cols[:, None] * inv], 1).astype(np.float32)  # N, 36
    ang = np.concatenate([ang, ang], 1)
    cos, sin = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]

    def rot(t):  # N, 16, 72
        return np.concatenate([-t[..., 36:], t[..., :36]], -1)

    for il in range(nl):
        b = f"v.blk.{il}."
        h = layer_norm(x, W[b + "ln1.weight"], W[b + "ln1.bias"], eps)
        qkv = h @ W[b + "attn_qkv.weight"].T + W[b + "attn_qkv.bias"]
        q, k, v = (qkv[:, i * 1152:(i + 1) * 1152].reshape(N, 16, 72) for i in range(3))
        q = q * cos + rot(q) * sin
        k = k * cos + rot(k) * sin
        o = np.empty((N, 16, 72), np.float32)
        for hh in range(16):
            s = q[:, hh] @ k[:, hh].T / np.sqrt(72.0)
            s = np.exp(s - s.max(-1, keepdims=True))
            o[:, hh] = (s / s.sum(-1, keepdims=True)) @ v[:, hh]
        x = x + o.reshape(N, 1152) @ W[b + "attn_out.weight"].T + W[b + "attn_out.bias"]
        h = layer_norm(x, W[b + "ln2.weight"], W[b + "ln2.bias"], eps)
        x = x + gelu_tanh(h @ W[b + "ffn_up.weight"].T + W[b + "ffn_up.bias"]) @ W[b + "ffn_down.weight"].T + W[b + "ffn_down.bias"]
    h = layer_norm(x, W["v.post_ln.weight"], W["v.post_ln.bias"], eps)
    # 2 x 2 groups: (row pair, col pair, 2, 2) -> one row of 4 x 1152, groups row-major
    h = h.reshape(gh // 2, 2, gw // 2, 2, 1152).transpose(0, 2, 1, 3, 4).reshape(N // 4, 4 * 1152)
    h = gelu_erf(h @ W["mm.0.weight"].T + W["mm.0.bias"])
    return h @ W["mm.2.weight"].T + W["mm.2.bias"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--mmproj", default=None, help="the mmproj GGUF (default: the mmproj setting in modelator.json)")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--dll", default=None)
    ap.add_argument("--dev", type=int, default=1)
    ap.add_argument("--save", default=None, help="save the reference embeddings (.npy)")
    a = ap.parse_args()
    a.mmproj = a.mmproj or cfg.abspath(cfg.resolve().get("mmproj"))
    if not a.mmproj:
        ap.error("no mmproj: pass --mmproj or set mmproj in modelator.json")
    raw, (gh, gw) = vision_prep.load_image(open(a.image, "rb").read(), max_tokens=a.max_tokens)
    rgb = np.frombuffer(raw, dtype=np.uint8).reshape(gh * 32, gw * 32, 3)
    print(f"image {a.image}: resized to {rgb.shape[1]} x {rgb.shape[0]}, {gh} x {gw} = {gh * gw} tokens")
    kv, W = load(a.mmproj)
    t = time.time()
    ref = encode(kv, W, rgb)
    print(f"numpy: {time.time() - t:.1f} s, out {ref.shape}, |ref| rms {np.sqrt((ref ** 2).mean()):.4f}")
    if a.save:
        np.save(a.save, ref)
    if a.dll:
        L = ctypes.CDLL(os.path.abspath(a.dll))
        L.mdl_vision_create.restype = ctypes.c_void_p
        L.mdl_vision_create.argtypes = [ctypes.c_char_p, ctypes.c_int]
        L.mdl_vision_encode.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        L.mdl_vision_destroy.argtypes = [ctypes.c_void_p]
        L.mdl_last_error.restype = ctypes.c_char_p
        v = L.mdl_vision_create(a.mmproj.encode(), a.dev)
        if not v:
            raise SystemExit(L.mdl_last_error().decode())
        out = np.zeros_like(ref, dtype=np.float32)
        for rep in range(3):
            t = time.time()
            if L.mdl_vision_encode(v, rgb.tobytes(), rgb.shape[0], rgb.shape[1], out.ctypes.data) != 0:
                raise SystemExit(L.mdl_last_error().decode())
            print(f"cuda: {(time.time() - t) * 1e3:.1f} ms")
        L.mdl_vision_destroy(v)
        d = out - ref
        cos_rows = (out * ref).sum(1) / (np.linalg.norm(out, axis=1) * np.linalg.norm(ref, axis=1))
        print(f"cuda vs numpy: rel rms {np.sqrt((d ** 2).mean() / (ref ** 2).mean()):.5f}, max abs {np.abs(d).max():.4f}, "
              f"row cosine min {cos_rows.min():.6f} mean {cos_rows.mean():.6f}")


if __name__ == "__main__":
    main()
