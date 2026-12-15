"""Perfect-gate bound: the best tok/s any draft-length rule could reach with the MTP head's drafts, if every pass ran at
the byte floor. From runs with a fixed 7 drafts (every pass verifies 8 tokens) and MODELATOR_SPEC_HIST=1, each pass's
accepted run a (0..7) is known; an oracle that drafts exactly a tokens commits the same a + 1 tokens (the drafts are a
chain, so their acceptance does not depend on how many follow) at the cost F(a + 1) + a * D, F the overlapped byte floor
of a pass verifying a + 1 tokens (floors.py) and D the floor cost of one draft row. Bound = sum(a + 1) / sum(cost).

usage: python -I gate_bound.py QUEUE.log FLOORS.txt [--draft-ms 0.29]
"""
import re
import sys

FIX = {"prose": "prose", "conv": "conv", "code": "struct"}  # fixture -> route dump used for its floors


def floors(path):
    F, cur = {}, None
    for line in open(path, encoding="utf-8", errors="replace"):
        m = re.match(r"  (\w+) \(\d+ reply tokens\)", line)
        if m:
            cur = m.group(1)
            F[cur] = {}
            continue
        m = re.match(r"    w=(\d+):.*overlapped ([\d.]+) ms", line)
        if m and cur:
            F[cur][int(m.group(1))] = float(m.group(2))
    return F


def runs(path):
    out, cur = [], None
    for line in open(path, encoding="utf-8-sig", errors="replace"):
        m = re.match(r"== \S+ \S+ (--.*)$", line.rstrip())
        if m:
            args = m.group(1)
            fx = re.search(r"basalt\\(\w+)\.ids", args)
            k = re.search(r"--spec (\d+)", args)
            cur = {"args": args, "fix": fx.group(1) if fx else "?", "k": int(k.group(1)) if k else 0,
                   "samp": "--temp" in args, "hist": {}, "tps": None}
            out.append(cur)
            continue
        if cur is None:
            continue
        m = re.match(r"spec_hist (\d+) (.*)$", line.strip())
        if m:
            cur["hist"][int(m.group(1))] = [int(x) for x in m.group(2).split()]
        m = re.search(r"gen \d+ tok [\d.]+ s \(([\d.]+) tok/s\)", line)
        if m:
            cur["tps"] = float(m.group(1))
    return [r for r in out if r["hist"]]


def main():
    a = sys.argv[1:]
    D = float(a[a.index("--draft-ms") + 1]) if "--draft-ms" in a else 0.29
    F = floors(a[1])
    print(f"draft row at the floor: {D:.2f} ms; F = overlapped floor of a pass (floors.py)")
    for r in runs(a[0]):
        f = F[FIX.get(r["fix"], r["fix"])]
        mode = "sampled" if r["samp"] else "greedy"
        for nt, h in sorted(r["hist"].items()):
            n = sum(h)
            toks = sum((acc + 1) * c for acc, c in enumerate(h))
            print(f"\n{r['fix']} {mode}, {nt} tokens a pass: {n} passes, {toks / n:.2f} tokens a pass, measured "
                  f"{r['tps']} tok/s")
            print("  accepted run: " + " ".join(f"{acc}:{c / n:.3f}" for acc, c in enumerate(h)))
            if nt != 8:
                continue
            for d, label in ((D, f"MTP rows ({D:.2f} ms)"), (0.0, "free drafts")):
                cost = sum((f[acc + 1] + acc * d) * c for acc, c in enumerate(h))
                fixed = n * (f[8] + 7 * d)
                print(f"  perfect gate, {label}: {toks / cost * 1e3:6.0f} tok/s at the floor "
                      f"(fixed 7 drafts at the floor: {toks / fixed * 1e3:.0f})")


if __name__ == "__main__":
    main()
