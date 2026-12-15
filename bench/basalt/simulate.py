"""What would make modelator faster on Basalt's fixtures: offline estimates from the runs of basalt.queue.

Usage: python bench/basalt/simulate.py RUNS_DIR      (writes RUNS_DIR/simulate.md and prints it)

Reads RUNS_DIR/replies.json and results.jsonl (report.py --out) and, when present, route_{fixture}.bin with
teacher_{fixture}.json (modelator.exe --route-dump).

1. Pass cost model. From the struct runs with a fixed draft count (every pass verifies K+1 tokens and computes K draft
   rows) and the run computing 3 rows but verifying 2 tokens, fit  ms/pass = a + b * (tokens verified - 1) + d * rows.
2. Copy drafting. Greedy decoding is deterministic, so any drafter that only looks at the text so far can be replayed
   on the plain reply: at each pass, the longest earlier match of the last n tokens (n = 4..1) proposes the tokens that
   followed it; the pass keeps the drafts that equal the reply, plus one token. Predicted speed = reply tokens / the
   modelled time of those passes. Passes longer than 4 tokens need a wider verify pass than the engine has (NTV = 4).
3. Expert overlap. Unique routed experts among w consecutive reply tokens (per layer, averaged), against 8 w without
   sharing: how much of a w-token pass's expert reading de-duplication could save.
"""
import json
import os
import struct
import sys

FIXTURES = ("struct", "conv", "prose")
EOS = (248046, 248044)


def load(d, name):
    p = os.path.join(d, name)
    return json.load(open(p)) if os.path.exists(p) else None


def vocab_of(r):
    a = r["args"].split()
    return int(a[a.index("--draft-vocab") + 1]) if "--draft-vocab" in a else 0


def fit_cost(results, vocab=151643):
    """least squares for ms/pass = a + b (tokens verified - 1) + d rows over the struct drafting runs (measured
    verified/pass and rows/pass; no dedup; this draft vocabulary). The plain run is left out: it is the single-step
    path, and without --mtp the experts are split differently."""
    pts = []
    for r in results:
        if r["fixture"] != "struct" or "passes" not in r or "dedup" in r["mode"] or vocab_of(r) != vocab:
            continue
        if r.get("build", "build_dev") != "build_dev":  # the model is for the build the queue measured
            continue
        pts.append((r["verified_per_pass"] - 1, r["rows_per_pass"], r["ms_per_pass"]))
    if len(pts) < 3:
        return None, pts
    # normal equations for 3 unknowns
    X = [(1.0, float(v), float(w)) for v, w, _ in pts]
    y = [t for _, _, t in pts]
    A = [[sum(x[i] * x[j] for x in X) for j in range(3)] for i in range(3)]
    B = [sum(x[i] * t for x, t in zip(X, y)) for i in range(3)]
    for c in range(3):  # Gaussian elimination
        p = max(range(c, 3), key=lambda r: abs(A[r][c]))
        A[c], A[p], B[c], B[p] = A[p], A[c], B[p], B[c]
        if abs(A[c][c]) < 1e-12:
            return None, pts
        for r in range(3):
            if r != c:
                f = A[r][c] / A[c][c]
                A[r] = [a - f * b for a, b in zip(A[r], A[c])]
                B[r] -= f * B[c]
    return [B[i] / A[i][i] for i in range(3)], pts


def copy_drafts(prompt, reply, cap, nmax=4):
    """replay suffix-match drafting on a greedy reply: returns the list of (drafts verified, drafts accepted)"""
    ctx = list(prompt)
    passes = []
    i = 0
    # n-gram -> the position after its latest occurrence, for occurrences whose next token is known
    idx = [dict() for _ in range(nmax + 1)]
    done = 0  # n-grams ending before this position are indexed

    while i < len(reply):
        while done < len(ctx) - 1:  # index every n-gram except the one ending at the last token (the query)
            for n in range(1, nmax + 1):
                if done - n + 1 >= 0:
                    idx[n][tuple(ctx[done - n + 1:done + 1])] = done + 1
            done += 1
        prop = []
        for n in range(nmax, 0, -1):
            if len(ctx) >= n:
                at = idx[n].get(tuple(ctx[len(ctx) - n:]))
                if at is not None:
                    prop = ctx[at:at + cap]
                    break
        acc = 0
        while acc < len(prop) and i + acc < len(reply) and prop[acc] == reply[i + acc]:
            acc += 1
        passes.append((len(prop), acc))
        step = min(acc + 1, len(reply) - i)
        ctx.extend(reply[i:i + step])
        i += step
    return passes


def overlap(path, meta, wmax=8):
    raw = open(path, "rb").read()
    nl, nt = struct.unpack("<ii", raw[:8])
    ids = struct.unpack(f"<{nl * nt * 8}i", raw[8:8 + nl * nt * 32])
    p0 = meta["prompt"]
    res = {}
    for w in range(1, wmax + 1):
        tot, cnt = 0, 0
        for il in range(nl):
            base = il * nt * 8
            for t in range(p0, nt - w + 1, w):
                s = set(ids[base + t * 8: base + (t + w) * 8])
                tot += len(s)
                cnt += 1
        res[w] = tot / cnt if cnt else 0.0
    return nl, nt - p0, res


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return 0
    d = sys.argv[1]
    replies = load(d, "replies.json") or {}
    results = []
    if os.path.exists(os.path.join(d, "results.jsonl")):
        results = [json.loads(l) for l in open(os.path.join(d, "results.jsonl")) if l.strip()]
    here = os.path.dirname(os.path.abspath(__file__))
    L = ["# Offline estimates for Basalt's fixtures", ""]

    coef, pts = fit_cost(results)
    L.append("## 1. Pass cost (struct)")
    L.append("")
    if coef:
        a, b, dr = coef
        L.append(f"ms/pass = {a:.2f} + {b:.2f} x (tokens verified - 1) + {dr:.2f} x draft rows "
                 f"(fit to {len(pts)} runs: " +
                 ", ".join(f"{v + 1:.2f} verified/{w:.2f} rows {t:.2f} ms" for v, w, t in pts) + ")")
        L.append("")
        for r in results:  # other settings against the model: what a draft row or an extra token costs there
            if r["fixture"] != "struct" or "passes" not in r or not r.get("rows_per_pass"):
                continue
            if vocab_of(r) != 151643:
                drow = (r["ms_per_pass"] - a - b * (r["verified_per_pass"] - 1)) / r["rows_per_pass"]
                L.append(f"- draft vocab {vocab_of(r)} ({r['mode']}): {drow:.2f} ms a draft row "
                         f"(acceptance {r['acceptance']:.3f}, {r['tok_s']:.1f} tok/s)")
            elif "dedup" in r["mode"] and r["verified_per_pass"] > 1:
                bx = (r["ms_per_pass"] - a - dr * r["rows_per_pass"]) / (r["verified_per_pass"] - 1)
                L.append(f"- {r['mode']}: {bx:.2f} ms an extra verified token ({r['tok_s']:.1f} tok/s)")
    else:
        L.append("not enough struct runs to fit (needs the fixed-K and rows runs of basalt.queue)")
    L.append("")

    L.append("## 2. Copy drafting replayed on the plain greedy replies")
    L.append("")
    L.append("| fixture | most drafts | passes | tokens/pass | drafts accepted | predicted tok/s | measured MTP best |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    for fx in FIXTURES:
        reply = replies.get(fx)
        if not reply:
            continue
        prompt = [int(x) for x in open(os.path.join(here, fx + ".ids")).read().replace(",", " ").split()]
        best = max((r["tok_s"] for r in results if r["fixture"] == fx and r["mode"] != "plain"
                    and r.get("same_as_plain", True)), default=0.0)
        for cap in (3, 4, 7, 8, 15):
            ps = copy_drafts(prompt, reply, cap)
            n = len(ps)
            acc = sum(a for _, a in ps)
            drafted = sum(v for v, _ in ps)
            pred = ""
            if coef:
                a, b, dr = coef
                ms = sum(a + b * v for v, _ in ps)  # no draft rows: the copies cost nothing to make
                pred = f"{1000 * len(reply) / ms:.0f}" + ("" if cap <= 3 else " *")
            L.append(f"| {fx} | {cap} | {n} | {len(reply) / n:.2f} | "
                     f"{acc}/{drafted} ({(acc / drafted if drafted else 0):.0%}) | {pred} | {best:.1f} |")
    L.append("")
    L.append("\\* needs verify passes wider than 4 tokens (NTV in src/kernels_verify.cuh); assumes the cost per extra "
             "token stays b.")
    L.append("")

    L.append("## 3. Expert overlap in the replies (routed experts per layer, unique among w consecutive tokens)")
    L.append("")
    any_route = False
    for fx in FIXTURES:
        rp, mp = os.path.join(d, f"route_{fx}.bin"), os.path.join(d, f"teacher_{fx}.json")
        if not (os.path.exists(rp) and os.path.exists(mp)):
            continue
        any_route = True
        nl, nrep, res = overlap(rp, json.load(open(mp)))
        L.append(f"- {fx} ({nrep} reply tokens, {nl} layers): " +
                 ", ".join(f"w={w} {u:.1f} ({u / (8 * w):.0%})" for w, u in res.items()))
    if not any_route:
        L.append("no route dumps yet (basalt.queue section 5)")
    md = "\n".join(L) + "\n"
    with open(os.path.join(d, "simulate.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
