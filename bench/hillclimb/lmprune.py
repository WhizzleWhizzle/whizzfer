"""Lossless LM-head pruning, offline estimate: how many rows need exact logits if a cheap head bounds every logit?
usage: python lmprune.py REF.npz   (uses final_norm and logits of the reference; output.weight from the trunk GGUF)
Bound kinds per row i (x = final_norm row):
  rank-r PCA:  logit_i = (W P)_i . (P^T x) + r_i . x_perp,  |r_i . x_perp| <= ||r_i|| ||x_perp||
  quantized:   logit_i = q_i . x + e_i . x,                 |e_i . x| <= ||e_i|| ||x||
Candidates for greedy: rows whose upper bound >= the exact logit of the approximate argmax; for top-20: >= the 20th
largest exact logit among the 64 best approximations."""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "ref_impl"))
import qwen4_ref as Q

z = np.load(sys.argv[1])
X = z["final_norm"].astype(np.float32)      # (P, 2048)
m = Q.Model() if hasattr(Q, "Model") else None
if m is None:
    cls = [getattr(Q, n) for n in dir(Q) if isinstance(getattr(Q, n), type) and hasattr(getattr(Q, n), "W")][0]
    m = cls()
t0 = time.time()
W = m.W("output.weight", keep=False)         # (248320, 2048) float32
print("W", W.shape, f"{time.time() - t0:.0f} s", flush=True)
L = X @ W.T                                  # exact logits of the dequantized head (float32)
ref = z["logits"]
print("max |X W^T - ref logits| =", float(np.abs(L - ref).max()), flush=True)
t0 = time.time()
G = (W.T.astype(np.float64) @ W.astype(np.float64))
ev, V = np.linalg.eigh(G)
V = V[:, ::-1].astype(np.float32); ev = ev[::-1]
print(f"eigh {time.time() - t0:.0f} s; energy in top 64/256/512/1024 dirs:",
      [round(float(ev[:r].sum() / ev.sum()), 3) for r in (64, 256, 512, 1024)], flush=True)
xe = (X @ V) ** 2
print("x energy in top 64/256/512/1024 W dirs:", [round(float((xe[:, :r].sum(1) / xe.sum(1)).mean()), 3) for r in (64, 256, 512, 1024)])
for r in (128, 256, 512):
    P = V[:, :r]
    WP = W @ P                               # (V, r)
    rn = np.linalg.norm(W - WP @ P.T, axis=1)  # ||r_i||
    cnt1, cnt20 = [], []
    for p in range(X.shape[0]):
        x = X[p]
        a = WP @ (P.T @ x)
        xp = np.linalg.norm(x - P @ (P.T @ x))
        U = a + rn * xp
        top = np.argpartition(-a, 64)[:64]
        ex = L[p, top]
        tau1 = ex.max()
        tau20 = np.sort(ex)[-20]
        cnt1.append(int((U >= tau1).sum())); cnt20.append(int((U >= tau20).sum()))
    print(f"rank {r}: head {r * 248320 / 1e6:.0f} MB int8; candidates greedy median {np.median(cnt1):.0f} p90 {np.percentile(cnt1, 90):.0f} max {max(cnt1)}; "
          f"top-20 median {np.median(cnt20):.0f} p90 {np.percentile(cnt20, 90):.0f}", flush=True)
# 4-bit and 2-bit symmetric per-32 quantization of the rows as the cheap head
for bits in (4, 3, 2):
    qm = 2 ** (bits - 1) - 1
    Wb = W.reshape(W.shape[0], -1, 32)
    s = np.abs(Wb).max(2, keepdims=True) / qm
    s[s == 0] = 1
    Wq = (np.clip(np.round(Wb / s), -qm - 1, qm) * s).reshape(W.shape)
    en = np.linalg.norm(W - Wq, axis=1)
    A = X @ Wq.T
    cnt1 = []
    for p in range(X.shape[0]):
        x = X[p]
        U = A[p] + en * np.linalg.norm(x)
        top = np.argpartition(-A[p], 64)[:64]
        cnt1.append(int((U >= L[p, top].max()).sum()))
    print(f"q{bits}: candidates greedy median {np.median(cnt1):.0f} p90 {np.percentile(cnt1, 90):.0f} max {max(cnt1)}", flush=True)
    del Wq, A
