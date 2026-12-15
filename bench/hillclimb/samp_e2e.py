"""Sampling through a running modelator server: the same seed gives the same reply, with drafting and without, and a
different seed gives another reply. Also a request at the server's defaults (no temperature: greedy) still works.

usage: python -I samp_e2e.py http://127.0.0.1:8092
Prints SAMPLING E2E OK / FAILED (exit 0 / 1).
"""
import json
import sys
import urllib.request

URL = sys.argv[1]
EXTRA = {"reasoning_effort": "off", "chat_template_kwargs": {"enable_thinking": False}}
MSG = [{"role": "user", "content": "Write a short story (two paragraphs) about a lighthouse keeper and a storm."}]


def post(path, body):
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def chat(seed, stream=False, **kw):
    body = dict(model="default", messages=MSG, max_tokens=200, temperature=0.6, top_p=0.95, top_k=20, seed=seed,
                **EXTRA, **kw)
    if not stream:
        j = post("/v1/chat/completions", body)
        return j["choices"][0]["message"]["content"], j.get("timings", {})
    body["stream"] = True
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    text, tim = "", {}
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            j = json.loads(line[5:])
            tim = j.get("timings") or tim
            for c in j.get("choices", []):
                text += (c.get("delta") or {}).get("content") or ""
    return text, tim


fails = []
mode0 = json.loads(urllib.request.urlopen(URL + "/api/status", timeout=30).read()).get("mode")
a, ta = chat(1234)
b, _ = chat(1234, stream=True)
c, _ = chat(99)
if a != b:
    fails.append("same seed, two requests (plain / streamed): replies differ")
if a == c:
    fails.append("different seeds gave the same reply")
if (ta.get("sampling") or {}).get("seed") != 1234:
    fails.append(f"timings do not report the sampling settings: {ta.get('sampling')}")
try:
    post("/api/settings", {"mode": "off"})
    d, td = chat(1234)
    if d != a:
        fails.append("same seed without drafting: reply differs from the drafted one")
finally:
    if mode0:
        post("/api/settings", {"mode": mode0})
g = post("/v1/chat/completions", dict(model="default", messages=MSG, max_tokens=40, **EXTRA))
if not g["choices"][0]["message"]["content"] or (g.get("timings", {}).get("sampling") or {}).get("temperature") != 0.0:
    fails.append("request without temperature: not greedy at the default settings")
print(f"sampled reply ({len(a)} chars, {ta.get('predicted_per_second', 0):.1f} tok/s with drafting): {a[:80]!r}...")
print("SAMPLING E2E " + ("OK" if not fails else "FAILED: " + "; ".join(fails)))
sys.exit(1 if fails else 0)
