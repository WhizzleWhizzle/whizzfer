"""Verdict of a gate run (gate.ps1): exactness, test results, selftest errors and server replies against the reference,
plus the speed table.

usage: python -I gate_check.py LOG [--tag TAG] [--write-ref]
Reference: bench/hillclimb/gate_ref.json (written with --write-ref from a run whose output is known good).
Exit 0 = pass, 1 = a check failed.
"""
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "basalt"))
import report  # noqa: E402

REF = os.path.join(HERE, "gate_ref.json")
RX_SELF = re.compile(r"selftest: worst rel err (.*)$")
RX_NUM = re.compile(r"([A-Za-z_][\w\- ]*?) ([\d.]+e[-+]\d+)")


def main():
    a = sys.argv[1:]
    log = a[0]
    tag = a[a.index("--tag") + 1] if "--tag" in a else os.path.basename(log)
    lines = report.read_log(log)
    fails = []
    # checks the queue ran (a failure there stops the queue, so look for its trace)
    txt = "\n".join(lines)
    if "check failed" in txt:
        fails.append("a check line failed (queue stopped): " + next(l for l in lines if "check failed" in l))
    if txt.count("spec test passed") < 5:
        fails.append(f"spec test passed {txt.count('spec test passed')} of 5 times (greedy x3, sampled x2)")
    if "samp test passed" not in txt:
        fails.append("no 'samp test passed' (sampling kernels vs the exact distribution)")
    # selftest worst errors
    st = {}
    for ln in lines:
        m = RX_SELF.search(ln)
        if m:
            for k, v in RX_NUM.findall(m.group(1)):
                st[k.strip().strip(",")] = float(v)
    rows = report.rows(report.parse(lines))
    plain = {r["fixture"]: r["ids_sha1"] for r in rows if r["mode"].startswith("plain") and not r["samp"]}
    srv = {}
    mj = os.path.join(HERE, "runs", f"gate_{tag}.multiturn.json")
    if os.path.exists(mj):
        srv["multiturn_sha1"] = hashlib.sha1(open(mj, "rb").read()).hexdigest()[:12]
    for ln in lines:
        if ln.startswith("SUMMARY "):
            srv["summary"] = json.loads(ln[8:])
    for r in rows:
        if not r["mode"].startswith("plain") and not r.get("same_as_plain"):
            fails.append(f"{r['fixture']} {r['mode']}: differs from plain from token {r.get('first_diff')}")
    # every fixture's four runs (plain / drafting, greedy / sampled) must be there: a run that failed to load or
    # crashed leaves no row, and its comparison would silently not happen
    fxs = a[a.index("--fixtures") + 1].split(",") if "--fixtures" in a else ["prose", "code", "conv"]
    have = {(r["fixture"], not r["mode"].startswith("plain"), bool(r["samp"])) for r in rows}
    for fx in fxs:
        for d in (False, True):
            for s in (False, True):
                if (fx, d, s) not in have:
                    fails.append(f"{fx} {'drafting' if d else 'plain'}{' sampled' if s else ''}: run missing "
                                 "(failed to load or crashed; see the log)")
    if "--write-ref" in a:
        json.dump({"plain": plain, "selftest": st, "multiturn_sha1": srv.get("multiturn_sha1"), "from": tag},
                  open(REF, "w"), indent=1)
        print(f"reference written to {REF}")
    ref = json.load(open(REF)) if os.path.exists(REF) else None
    if ref:
        for fx, h in plain.items():
            if fx in ref["plain"] and ref["plain"][fx] != h:
                fails.append(f"{fx}: plain reply {h} differs from the reference {ref['plain'][fx]}")
        for k, v in st.items():
            rv = ref["selftest"].get(k)
            if rv is not None and v > rv * 1.05 + 1e-12:
                fails.append(f"selftest {k}: {v:.3g} worse than the reference {rv:.3g}")
        if ref.get("multiturn_sha1") and srv.get("multiturn_sha1") and ref["multiturn_sha1"] != srv["multiturn_sha1"]:
            fails.append(f"server replies {srv['multiturn_sha1']} differ from the reference {ref['multiturn_sha1']}")
        if srv.get("multiturn_sha1") and "SAMPLING E2E OK" not in txt:
            fails.append("server sampling check (samp_e2e.py) did not pass")
        if srv.get("multiturn_sha1") and "MT HARNESS OK" not in txt:
            fails.append("multi-turn harness (mt_harness.py): drafting changed a reply or reuse, or it did not run")
        if ref.get("multiturn_sha1") and not srv.get("multiturn_sha1"):
            fails.append("no server replies (server run missing or failed)")
    else:
        print("no reference yet (run with --write-ref on a known-good build)")
    print(f"gate {tag}")
    for r in rows:
        tp = r.get("tokens_per_pass", 1.0)
        ms = r.get("ms_per_pass") or r.get("ms_per_token")
        print(f"  {r['fixture']:6s} {r['mode']:40s} {r['tok_s']:7.1f} tok/s  {tp:4.2f} tok/pass  {ms:6.2f} ms/pass  "
              f"{r['ids_sha1']}")
    if st:
        print("  selftest " + ", ".join(f"{k} {v:.3g}" for k, v in st.items()))
    if "summary" in srv:
        s = srv["summary"]
        print("  server " + ", ".join(f"{k} {v}" for k, v in s.items() if k not in ("label", "time")))
    print("PASS" if not fails else "FAIL\n  " + "\n  ".join(fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
