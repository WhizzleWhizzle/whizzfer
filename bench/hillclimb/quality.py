"""Quality gate against the NumPy reference (ref_impl/qwen4_ref.py): mean / median KL(ref || engine) over the full
vocabulary and top-1 agreement, per logits file (modelator.exe --tokens-file runs/q249.ids --logits-out FILE, decode path;
add --chunked for the prompt path). The reference: runs/ref_long_small.npz (249 positions).

    python -I quality.py REF.npz LABEL=logits.bin [LABEL=logits.bin ...]
"""
import sys
import numpy as np


def stats(ref, lg):
    T = ref.shape[0]
    lg = lg[:T]
    kls, agree = [], 0
    for t in range(T):
        a, b = ref[t].astype(np.float64), lg[t].astype(np.float64)
        pa = np.exp(a - a.max()); pa /= pa.sum()
        lb = b - b.max(); lb -= np.log(np.exp(lb).sum())
        la = np.log(pa + 1e-300)
        kls.append(float(np.sum(pa * (la - lb))))
        agree += int(a.argmax() == b.argmax())
    return float(np.mean(kls)), float(np.median(kls)), agree, T


def main():
    ref = np.load(sys.argv[1])["logits"]
    V = ref.shape[1]
    for arg in sys.argv[2:]:
        label, path = arg.split("=", 1)
        lg = np.fromfile(path, np.float32).reshape(-1, V)
        m, med, ag, T = stats(ref, lg)
        print(f"{label:24s} positions {T}  mean KL {m:.4f}  median KL {med:.5f}  top-1 agree {ag}/{T}")


if __name__ == "__main__":
    main()
