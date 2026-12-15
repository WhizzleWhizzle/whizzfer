"""Byte floors: the weight bytes one decode step reads, by category and by GPU, and for multi-token passes the unique
routed experts per window (from route dumps), with the time those bytes take at each card's achievable bandwidth.

usage: python -I floors.py MODEL.gguf [--split 25] [--routes DIR] [--bw0 800] [--bw1 400]
  --split L     experts of layers L..39 on GPU 1 (the 3070); the rest of the model is on GPU 0
  --routes DIR  folder with route_{fixture}.bin + teacher_{fixture}.json (bench/basalt/runs)
  --bw0/--bw1   achievable GB/s of GPU 0 / GPU 1 (defaults: ~89% of 896 and 448)
"""
import json
import os
import re
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools"))
import gguf_info  # noqa: E402

NL, NEXP, NUSED = 40, 256, 8


def main():
    a = sys.argv[1:]
    path = a[0]
    opt = lambda k, d: type(d)(a[a.index(k) + 1]) if k in a else d
    split, bw0, bw1 = opt("--split", 25), opt("--bw0", 800.0), opt("--bw1", 400.0)
    routes = opt("--routes", "")
    _, kv, tensors, _ = gguf_info.read(path)
    cat = {}
    exp_layer = {}  # bytes of all experts of a layer (gate+up+down)

    def add(k, n):
        cat[k] = cat.get(k, 0) + n

    for name, dims, t, _ in tensors:
        n = gguf_info.nbytes(dims, t)
        m = re.match(r"blk\.(\d+)\.(.*)\.(weight|bias)$", name) or re.match(r"blk\.(\d+)\.(.*)$", name)
        if not m:
            if name.startswith("token_embd"):
                add("embedding row", n / dims[1])
            elif name.startswith("output.") or name == "output.weight":
                add("lm head", n)
            else:
                add("output hc / norms", n)
            continue
        il, base = int(m.group(1)), m.group(2)
        if il >= NL:
            add("mtp head (blk.40, per draft row: dense part)", n if "exps" not in base else n * NUSED / NEXP)
            continue
        if "_exps" in base:
            exp_layer[il] = exp_layer.get(il, 0) + n
        elif base.startswith("hc_"):
            add("hyper-connection mixing", n)
        elif base.startswith("ffn_gate_inp") and "shexp" not in base:
            add("router (F32)", n)
        elif "shexp" in base:
            add("shared expert", n)
        elif base.startswith(("ple_key", "ple_value")):
            add("ple (key/value)", n)
        elif base.startswith(("attn_", "indexer", "ssm_")):
            add("attention / GDN projections", n)
        else:
            add("other per-layer", n)
    per_exp = {il: b / NEXP for il, b in exp_layer.items()}
    e0 = sum(per_exp[il] * NUSED for il in range(split))
    e1 = sum(per_exp[il] * NUSED for il in range(split, NL))
    dense0 = sum(v for k, v in cat.items() if not k.startswith("mtp"))
    MB = 1e6
    print(f"model {os.path.basename(path)}, split {split} (experts of layers {split}-39 on GPU 1)")
    print(f"one expert (gate+up+down): {per_exp[0] / MB:.3f} MB; 8 routed experts a layer: {per_exp[0] * 8 / MB:.2f} MB")
    print("bytes one token reads:")
    for k, v in sorted(cat.items(), key=lambda x: -x[1]):
        print(f"  {k:45s} {v / MB:9.2f} MB")
    print(f"  {'routed experts, GPU 0 (layers 0-%d)' % (split - 1):45s} {e0 / MB:9.2f} MB")
    print(f"  {'routed experts, GPU 1 (layers %d-39)' % split:45s} {e1 / MB:9.2f} MB")
    t0, t1 = (dense0 + e0) / (bw0 * 1e6), e1 / (bw1 * 1e6)  # ms
    print(f"GPU 0 total {(dense0 + e0) / MB:.1f} MB = {t0:.3f} ms at {bw0:.0f} GB/s; "
          f"GPU 1 {e1 / MB:.1f} MB = {t1:.3f} ms at {bw1:.0f} GB/s")
    print(f"serial floor (cards one after the other) {t0 + t1:.3f} ms = {1000 / (t0 + t1):.0f} tok/s; "
          f"if fully overlapped {max(t0, t1):.3f} ms = {1000 / max(t0, t1):.0f} tok/s")
    # the best split for a single token if the two cards worked at the same time: GPU 1 takes layers L..39
    best = min(range(NL + 1), key=lambda L: max((dense0 + sum(per_exp[i] * 8 for i in range(L))) / bw0,
                                                  sum(per_exp[i] * 8 for i in range(L, NL)) / bw1))
    tb0 = (dense0 + sum(per_exp[i] * 8 for i in range(best))) / (bw0 * 1e6)
    tb1 = sum(per_exp[i] * 8 for i in range(best, NL)) / (bw1 * 1e6)
    print(f"balanced split for overlapped cards: {best} -> GPU 0 {tb0:.3f} ms, GPU 1 {tb1:.3f} ms")
    if not routes:
        return
    lm = cat.get("lm head", 0)
    dense_nolm = dense0 - lm
    print("\nmulti-token passes (w tokens verified together): unique routed experts per layer and the byte floor")
    print("(dense weights read once per pass; the LM head once per pass when the logits of all rows come from one "
          "read of it)")
    for fx in ("prose", "conv", "struct", "code"):
        rp, mp = os.path.join(routes, f"route_{fx}.bin"), os.path.join(routes, f"teacher_{fx}.json")
        if not (os.path.exists(rp) and os.path.exists(mp)):
            continue
        raw = open(rp, "rb").read()
        nl, nt = struct.unpack("<ii", raw[:8])
        ids = struct.unpack(f"<{nl * nt * 8}i", raw[8:8 + nl * nt * 32])
        p0 = json.load(open(mp))["prompt"]
        print(f"  {fx} ({nt - p0} reply tokens)")
        for w in range(1, 9):
            u0 = u1 = 0.0
            cnt = 0
            for t in range(p0, nt - w + 1, w):
                for il in range(nl):
                    s = len(set(ids[il * nt * 8 + t * 8: il * nt * 8 + (t + w) * 8]))
                    if il < split:
                        u0 += s * per_exp[il]
                    else:
                        u1 += s * per_exp[il]
                cnt += 1
            u0, u1 = u0 / cnt, u1 / cnt
            g0 = (dense_nolm + lm + u0) / (bw0 * 1e6)
            g1 = u1 / (bw1 * 1e6)
            print(f"    w={w}: experts/layer {(u0 + u1) / (per_exp[0] * nl):5.1f}; GPU 0 {(dense_nolm + lm + u0) / MB:7.1f} MB "
                  f"{g0:.3f} ms, GPU 1 {u1 / MB:6.1f} MB {g1:.3f} ms; serial {g0 + g1:.3f} ms "
                  f"({w / (g0 + g1) * 1000:.0f} tok/s at full acceptance), overlapped {max(g0, g1):.3f} ms "
                  f"({w / max(g0, g1) * 1000:.0f} tok/s)")


if __name__ == "__main__":
    main()
