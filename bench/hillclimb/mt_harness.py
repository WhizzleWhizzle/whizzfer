"""Multi-turn exactness harness: the server's own Model / Chat classes (server/serve.py) driven through turn 1 and turn
2 of bench/mtp/multiturn.py (turn 2 reuses turn 1's cached prefix), with drafting on or off per turn, all in one
engine load. Every scenario must give the plain replies (greedy output does not depend on drafting).

    python -I mt_harness.py OUT.json [--set key=value ...] [--threads] [--draft-first]

--threads: every turn runs in a new thread (as the server's requests do); --draft-first: start with draft / draft.

Scenarios (turn 1 / turn 2): plain / plain (the reference), draft / draft (the server's path), draft / plain,
plain / draft, draft / draft again. Prints the first token where each differs from the reference.
"""
import json
import os
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "server"))
import settings as cfg  # noqa: E402
import serve  # noqa: E402

EOS = serve.EOS
KW = {"reasoning_effort": "off", "chat_template_kwargs": {"enable_thinking": False}}


def gen(model, ids, spec, max_tokens):
    """the server handler's greedy loop (stream or not: the same engine calls)"""
    if spec and not model.spec:  # switch only when it changes (the server never switches in multiturn.py)
        model.set_drafting(model.v_drafts, model.v_pd, model.v_pv)
    elif not spec and model.spec:
        model.set_drafting(0)
    nxt, reused = model.start(ids)
    out = []
    if model.spec:
        model.spec_begin(nxt)
        while len(out) < max_tokens:
            if nxt in EOS:
                break
            out.append(nxt)
            if len(out) >= max_tokens or len(model.seq) >= model.ctx - 2:
                break
            new = model.spec_step(nxt)
            for tok in new[:-1]:
                if tok in EOS or len(out) >= max_tokens:
                    break
                out.append(tok)
            else:
                nxt = new[-1]
                continue
            break
    while not model.spec and len(out) < max_tokens:
        if nxt in EOS:
            break
        out.append(nxt)
        more = len(out) < max_tokens and len(model.seq) < model.ctx - 1
        if more:
            model.launch(nxt)
        if not more:
            break
        nxt = model.wait()
    return out, reused


def main():
    a = sys.argv[1:]
    out_path = a[0]
    over = {}
    for i, x in enumerate(a):
        if x == "--set":
            k, val = a[i + 1].split("=", 1)
            over[k.strip()] = val.strip()
    v = cfg.resolve(over, None)
    chat = serve.Chat(cfg.abspath(v["tokenizer"]))
    m = serve.Model(v)
    m.v_drafts, m.v_pd, m.v_pv = v["drafts"], v["p_draft"], v["p_verify"]
    m.set_sampling(0.0, 1.0, 0, 0)
    m1 = [{"role": "user", "content": "Explain in three short paragraphs why the sky is blue."}]
    res = {}
    threads = "--threads" in a

    def run(*args):
        if not threads:
            return gen(*args)
        box = []
        th = threading.Thread(target=lambda: box.append(gen(*args)))
        th.start()
        th.join()
        return box[0]

    sc = [("plain/plain", False, False), ("draft/draft", True, True), ("draft/plain", True, False),
          ("plain/draft", False, True), ("draft/draft#2", True, True)]
    if "--draft-first" in a:
        sc = [("draft/draft", True, True), ("plain/plain", False, False)] + sc[2:]
    for name, s1, s2 in sc:
        if name != sc[0][0]:  # the first scenario starts from the fresh load, as the server's first request
            m.lib.mdl_reset(m.h)
            m.seq = []
        t1, _ = run(m, chat.prompt_ids({"messages": m1, **KW}), s1, 300)
        r1 = chat.tok.decode(t1, skip_special_tokens=False)
        m2 = m1 + [{"role": "assistant", "content": r1},
                   {"role": "user", "content": "Now explain why sunsets are red, in two paragraphs."}]
        t2, reused = run(m, chat.prompt_ids({"messages": m2, **KW}), s2, 300)
        res[name] = {"turn1": t1, "turn2": t2, "reused": reused}
        if "plain/plain" not in res:
            print(f"{name:14s} turn1 {len(t1)} tokens, turn2 {len(t2)} tokens (reused {reused})", flush=True)
            continue
        ref = res["plain/plain"]
        d1 = next((i for i, (x, y) in enumerate(zip(t1, ref["turn1"])) if x != y), None)
        d2 = next((i for i, (x, y) in enumerate(zip(t2, ref["turn2"])) if x != y), None)
        print(f"{name:14s} turn1 {len(t1)} tokens{'' if d1 is None else f' DIFFERS at {d1}'}, turn2 {len(t2)} "
              f"tokens (reused {reused}){'' if d2 is None else f' DIFFERS at {d2}'}", flush=True)
    for name in [n for n, _, _ in sc if n != "plain/plain"][:1]:
        if "plain/plain" in res and sc[0][0] == name:
            r, ref = res[name], res["plain/plain"]
            d1 = next((i for i, (x, y) in enumerate(zip(r["turn1"], ref["turn1"])) if x != y), None)
            d2 = next((i for i, (x, y) in enumerate(zip(r["turn2"], ref["turn2"])) if x != y), None)
            print(f"{name:14s} (first) turn1{'' if d1 is None else f' DIFFERS at {d1}'}, turn2"
                  f"{' same' if d2 is None else f' DIFFERS at {d2}'}", flush=True)
    json.dump(res, open(out_path, "w"), indent=0)
    bad = any(r["turn1"] != res["plain/plain"]["turn1"] or r["turn2"] != res["plain/plain"]["turn2"] for r in res.values())
    no_reuse = [n for n, r in res.items() if not r["reused"]]  # turn 2 must extend turn 1's fed tokens
    if no_reuse:
        print("turn 2 did not reuse the cached prefix in: " + ", ".join(no_reuse))
    print("MT HARNESS " + ("DIFFERS" if bad or no_reuse else "OK"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
