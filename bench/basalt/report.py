"""Results of bench/basalt/basalt.queue from its log.

Usage: python bench/basalt/report.py LOG [--teacher DIR] [--out DIR]
    --teacher DIR   write DIR/teacher_{fixture}.ids: the fixture's prompt + the plain greedy reply (for --route-dump)
    --out DIR       write DIR/results.jsonl and DIR/results.md
Without options it prints the table.

A run is one "== HH:MM:SS build ARGS" block of the log (queue.ps1 / guarded.ps1). With --repeat 2 the last of its
result lines counts (the first includes CUDA graph capture). A run the watchdog stopped is dropped; when a line was run
more than once, the last complete run counts.
"""
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURES = ("struct", "conv", "prose", "code")
# Basalt community-1 results (basalt bench --community, NVFP4, one GPU; conv/prose sampled at temperature 0.6, struct
# greedy), the range of the submitted rows on 2026-12-07
BASALT = {
    "RTX 5070 Ti": {"struct": (601, 734), "conv": (265, 373), "prose": (226, 275)},
    "RTX 5060 Ti 16GB": {"struct": (386, 413), "conv": (158, 197), "prose": (135, 169)},
}
RX_RUN = re.compile(r"^== \d\d:\d\d:\d\d (\S+) (--.*)$")
RX_RES = re.compile(r"prompt (\d+) tok ([\d.]+) s .*?gen (\d+) tok ([\d.]+) s \(([\d.]+) tok/s\)"
                    r"(?:\s+draft acceptance ([\d.]+)\s+passes (\d+), tokens/pass ([\d.]+), verified/pass ([\d.]+), "
                    r"draft rows/pass ([\d.]+))?")


def read_log(path):
    raw = open(path, "rb").read()
    # PowerShell 5.1's Tee-Object writes UTF-16; other writers may append UTF-8
    if raw.count(b"\x00") > len(raw) // 4:
        txt = raw.decode("utf-16-le", errors="replace")
    else:
        txt = raw.decode("utf-8", errors="replace")
    return txt.replace("\ufeff", "").splitlines()


def parse(lines):
    runs, cur = [], None
    for ln in lines:
        ln = ln.rstrip()
        m = RX_RUN.match(ln)
        if m:
            cur = {"build": m.group(1), "args": m.group(2).strip(), "res": None, "ids": None, "exit": None,
                   "stopped": False}
            runs.append(cur)
            continue
        if cur is None:
            continue
        m = RX_RES.search(ln)
        if m:
            cur["res"] = m
            cur["ids"] = None
        elif ln.startswith("ids:"):
            cur["ids"] = [int(x) for x in ln[4:].split()]
        elif re.match(r"^exit -?\d+$", ln):
            cur["exit"] = int(ln.split()[1])
        elif "run stopped by the watchdog" in ln:
            cur["stopped"] = True
    done = {}
    for r in runs:
        if r["stopped"] or r["exit"] != 0:
            continue
        done[r["args"]] = r  # the last complete run of the same arguments
    return list(done.values())


def opt(args, name, default=None):
    a = args.split()
    return a[a.index(name) + 1] if name in a else default


def fixture_of(args):
    f = opt(args, "--tokens-file", "")
    for k in FIXTURES:
        if f.replace("\\", "/").endswith(f"/{k}.ids"):
            return k
    return None


def samp_of(args):
    """'' for greedy, else the sampling settings ('T 0.6 p 0.95 k 20 seed 1'): runs pair only with the same ones"""
    t = opt(args, "--temp")
    if not t or float(t) <= 0:
        return ""
    s = f"T {float(t):g}"
    if opt(args, "--top-p"):
        s += f" p {float(opt(args, '--top-p')):g}"
    if opt(args, "--top-k"):
        s += f" k {opt(args, '--top-k')}"
    return s + f" seed {opt(args, '--seed', '1')}"


def mode_of(args):
    sp = samp_of(args)
    return mode_of_greedy(args) + (f", {sp}" if sp else "")


def mode_of_greedy(args):
    a = args.split()
    if "--spec" not in a:
        # the expert split changes rounding (5070 Ti vs 3070 kernels), so a plain run with the drafting runs' split
        # (--mtp loads the head, which moves the automatic split to 25) is the exact reference
        return "plain" + (", head loaded" if "--mtp" in a else "") + (
            f", split {opt(args, '--split')}" if "--split" in a else "")
    # a --trunk from the folder of the patched file = the Dec 7 ("1207") MTP head; the default model has the old one
    return mode_spec(args, a) + (", new head" if "mtp1207" in opt(args, "--trunk", "") else "")


def mode_spec(args, a):
    k, p, v = opt(args, "--spec"), float(opt(args, "--spec-p", 0)), float(opt(args, "--spec-pv", 0))
    if p == 0 and v == 0:
        m = f"K={k} fixed"
    elif p == 0 and v > 1:
        m = f"{k} rows, 1 verified"
    else:
        m = f"conf {p:g}/{v:g}, up to {k}"
    for d in ("--dedup", "--dedup2", "--dedup3"):
        if d in a:
            m += ", " + d[2:]
    dv = opt(args, "--draft-vocab")
    if dv and dv != "151643":
        m += f", vocab {dv}"
    return m


def rows(runs):
    out = []
    for r in runs:
        fx = fixture_of(r["args"])
        if not fx or r["res"] is None:
            continue
        m = r["res"]
        gen, secs = int(m.group(3)), float(m.group(4))
        mode = mode_of(r["args"]) + ("" if r["build"] == "build_dev" else f" [{r['build']}]")
        row = {"fixture": fx, "mode": mode, "samp": samp_of(r["args"]), "build": r["build"], "args": r["args"],
               "prompt": int(m.group(1)),
               "gen": gen, "secs": secs, "tok_s": float(m.group(5)),
               "eos": bool(r["ids"]) and r["ids"][-1] in (248046, 248044),
               "ids_sha1": hashlib.sha1(" ".join(map(str, r["ids"] or [])).encode()).hexdigest()[:12]}
        if m.group(6):
            passes = int(m.group(7))
            row.update(acceptance=float(m.group(6)), passes=passes, tokens_per_pass=float(m.group(8)),
                       verified_per_pass=float(m.group(9)), rows_per_pass=float(m.group(10)),
                       ms_per_pass=1000 * secs / passes if passes else None)
        else:
            row["ms_per_token"] = 1000 * secs / gen if gen else None
        row["_ids"] = r["ids"] or []
        out.append(row)
    # exactness: every drafting run vs the plain run of its fixture (and sampling settings: same seed, same tokens)
    plain = {}
    for r in out:  # prefer a plain run with the drafting split ("plain, head loaded" / "plain, split 25")
        key = (r["fixture"], r["samp"])
        if r["mode"].startswith("plain") and (key not in plain or not r["mode"].startswith("plain,")):
            plain[key] = r["_ids"]
    for r in out:
        ref = plain.get((r["fixture"], r["samp"]))
        if r["mode"].startswith("plain") or ref is None:
            continue
        ids = r["_ids"]
        same = ids == ref
        r["same_as_plain"] = same
        if not same:
            n = min(len(ids), len(ref))
            r["first_diff"] = next((i for i in range(n) if ids[i] != ref[i]), n)
    return out


def table(out):
    L = ["| fixture | mode | tokens | tok/s | tokens/pass | ms/pass | acceptance | same tokens as plain |",
         "|---|---|---:|---:|---:|---:|---:|---|"]
    for fx in FIXTURES:
        for r in [r for r in out if r["fixture"] == fx]:
            same = "" if r["mode"].startswith("plain") else ("yes" if r.get("same_as_plain") else
                                                     f"NO (from token {r.get('first_diff')})")
            L.append(f"| {fx} | {r['mode']} | {r['gen']}{'' if r['eos'] else ' (no EOS)'} | {r['tok_s']:.1f} | "
                     f"{r.get('tokens_per_pass', 1.0):.2f} | "
                     f"{r.get('ms_per_pass') or r.get('ms_per_token'):.2f} | "
                     f"{('%.3f' % r['acceptance']) if 'acceptance' in r else ''} | {same} |")
    L += ["", "Basalt community-1 (NVFP4, one GPU; conv and prose sampled at temperature 0.6, struct greedy):", ""]
    for gpu, v in BASALT.items():
        L.append(f"- {gpu}: " + ", ".join(f"{k} {a}-{b} tok/s" for k, (a, b) in v.items()))
    best = {}
    for r in out:
        if not r["mode"].startswith("plain") and r.get("same_as_plain") is False:
            continue
        if r["tok_s"] > best.get(r["fixture"], (0, ""))[0]:
            best[r["fixture"]] = (r["tok_s"], r["mode"])
    L += ["", "Best exact mode per fixture: " + ", ".join(f"{k} {v[0]:.1f} tok/s ({v[1]})" for k, v in best.items())]
    return "\n".join(L)


def main():
    a = sys.argv[1:]
    if not a or a[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    out = rows(parse(read_log(a[0])))
    if "--teacher" in a:
        d = a[a.index("--teacher") + 1]
        os.makedirs(d, exist_ok=True)
        for r in out:
            if not r["mode"].startswith("plain"):
                continue
            prompt = [int(x) for x in open(os.path.join(HERE, r["fixture"] + ".ids")).read().replace(",", " ").split()]
            with open(os.path.join(d, f"teacher_{r['fixture']}.ids"), "w", newline="\n") as f:
                f.write(",".join(map(str, prompt + r["_ids"])) + "\n")
            # the split point for simulate.py
            with open(os.path.join(d, f"teacher_{r['fixture']}.json"), "w") as f:
                json.dump({"prompt": len(prompt), "reply": len(r["_ids"])}, f)
            print(f"teacher_{r['fixture']}.ids: {len(prompt)} + {len(r['_ids'])} ids")
    md = table(out)
    if "--out" in a:
        d = a[a.index("--out") + 1]
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "results.jsonl"), "w") as f:
            for r in out:
                f.write(json.dumps({k: v for k, v in r.items() if not k.startswith("_")}) + "\n")
        with open(os.path.join(d, "replies.json"), "w") as f:
            json.dump({r["fixture"]: r["_ids"] for r in out if r["mode"].startswith("plain")}, f)
        with open(os.path.join(d, "results.md"), "w", encoding="utf-8") as f:
            f.write(md + "\n")
    if "--teacher" not in a:
        print(md)
    bad = [r for r in out if r.get("same_as_plain") is False]
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
