"""Draft-length rules replayed on per-pass dumps (MODELATOR_SPEC_DUMP, every pass computing and verifying 7 drafts).

Each dumped pass gives the accepted run a (0..7) and the chain confidences c[0..6] of its 7 drafts (c[j] = product of
the draft head's top probability over rows 0..j). A rule (K most drafts, p_draft, p_verify; the engine's rule) computes
row 0 and row j >= 1 while c[j-1] >= p_draft (j < K), and verifies draft 0 and draft n >= 1 while c[n] >= p_verify
(n < rows). The pass then commits min(a, m) + 1 tokens (m drafts verified) at the cost C(m + 1, rows) of the pass cost
model. Passes are treated as independent samples (renewal approximation): rate = sum(tokens) / sum(cost).

Cost model from timed runs (ms a pass, prose; see the queue that made them):
  Tfix[k]  k drafts computed and verified, no confidence kernels (k = 1..7; missing k interpolated)
  b        one more draft row computed with its confidence kernels (NT fixed)
  g        the confidence kernels of one row
C(NT, r) = Tfix[NT - 1] + (r - (NT - 1)) * b + (NT - 1) * g

usage: python -I rule_sim.py --cost "T1,T2,T3,T5,T7" --b B --g G DUMP...
"""
import itertools
import sys


def load(path):
    passes = []
    for line in open(path):
        if line.startswith("#"):
            continue
        v = line.split()
        nt, a = int(v[0]), int(v[1])
        if nt != 8 or len(v) != 9:
            continue
        passes.append((a, [float(x) for x in v[2:]]))
    return passes


def rule(c, K, pd, pv):
    r = 1
    while r < K and c[r - 1] >= pd:
        r += 1
    m = 1
    while m < r and c[m] >= pv:
        m += 1
    return r, m


def rate(passes, K, pd, pv, C):
    toks = cost = 0.0
    for a, c in passes:
        r, m = rule(c, K, pd, pv)
        toks += min(a, m) + 1
        cost += C(m + 1, r)
    return toks / cost * 1e3, toks / len(passes)


def main():
    a = sys.argv[1:]
    opt = lambda k, d: a[a.index(k) + 1] if k in a else d
    t = [float(x) for x in opt("--cost", "").split(",")]
    tfix = {1: t[0], 2: t[1], 3: t[2], 5: t[3], 7: t[4]}
    tfix[4] = (tfix[3] + tfix[5]) / 2
    tfix[6] = (tfix[5] + tfix[7]) / 2
    b, g = float(opt("--b", "0.5")), float(opt("--g", "0.02"))
    C = lambda nt, r: tfix[nt - 1] + (r - (nt - 1)) * b + (nt - 1) * g
    files = [x for x in a if not x.startswith("--") and x not in (opt("--cost", ""), opt("--b", ""), opt("--g", ""))]
    pds = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]
    pvs = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    for f in files:
        P = load(f)
        cur = rate(P, 3, 0.7, 0.4, C)
        best = max(((rate(P, K, pd, pv, C), K, pd, pv) for K, pd, pv in itertools.product(range(1, 8), pds, pvs)),
                   key=lambda x: x[0][0])
        print(f"{f}: {len(P)} passes; today's rule (3, 0.7, 0.4) {cur[0]:.1f} tok/s ({cur[1]:.2f} a pass); "
              f"best ({best[1]}, {best[2]}, {best[3]}) {best[0][0]:.1f} ({best[0][1]:.2f} a pass), "
              f"{(best[0][0] / cur[0] - 1) * 100:+.1f}%")
        for K in range(1, 8):
            bk = max(((rate(P, K, pd, pv, C), pd, pv) for pd, pv in itertools.product(pds, pvs)), key=lambda x: x[0][0])
            print(f"   K {K}: best ({bk[1]}, {bk[2]}) {bk[0][0]:.1f}")
    # one rule for all files: the geometric mean
    if len(files) > 1:
        Ps = [load(f) for f in files]
        def gm(K, pd, pv):
            p = 1.0
            for P in Ps:
                p *= rate(P, K, pd, pv, C)[0]
            return p ** (1 / len(Ps))
        cur = gm(3, 0.7, 0.4)
        best = max(((gm(K, pd, pv), K, pd, pv) for K, pd, pv in itertools.product(range(1, 8), pds, pvs)))
        print(f"all files, geometric mean: today's {cur:.1f}, best ({best[1]}, {best[2]}, {best[3]}) {best[0]:.1f} "
              f"({(best[0] / cur - 1) * 100:+.1f}%)")


if __name__ == "__main__":
    main()
