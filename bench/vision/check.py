"""Runs a fixed set of chat requests (text only and with images) against an OpenAI-compatible server and saves the
replies, so two engines can be compared reply by reply (greedy decoding: equal engines give equal text).

  python bench/vision/check.py URL OUT.json [--only text|image] [--max-tokens N] [--llama]
  python bench/vision/check.py --compare A.json B.json

--llama: the server is llama-server (b13002 with --mmproj; asks it for greedy top-1 and no prompt cache). The test
images have sides in whole 32-pixel cells, so neither engine resizes them.
"""
import argparse, base64, json, os, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def data_url(path):
    ext = os.path.splitext(path)[1].lstrip(".").lower().replace("jpg", "jpeg")
    return f"data:image/{ext};base64," + base64.b64encode(open(path, "rb").read()).decode()


def img(name):
    return {"type": "image_url", "image_url": {"url": data_url(os.path.join(HERE, name))}}


def filler(chars):
    src = open(os.path.join(ROOT, "src", "engine.cu"), encoding="utf-8").read()
    return src[:chars]


def cases():
    long_text = filler(9000)
    return [
        ("text_prose", "text", [{"role": "user", "content": "Write a short paragraph on why the sky is blue."}]),
        ("text_code", "text", [{"role": "user", "content": "Write a Python function that checks whether a string is a palindrome, with a docstring."}]),
        ("text_long", "text", [{"role": "user", "content": long_text + "\n\nSummarize what this code does in three sentences."}]),
        ("img_shapes", "image", [{"role": "user", "content": [img("shapes_512x384.png"),
                                                              {"type": "text", "text": "Describe this image: list each shape with its colour and where it is, and quote any text."}]}]),
        ("img_ui", "image", [{"role": "user", "content": [img("uichat_1024x640.png"),
                                                          {"type": "text", "text": "What application is this? Read out the large title and the numbers you can see."}]}]),
        ("img_two", "image", [{"role": "user", "content": [img("shapes_512x384.png"), img("uichat_1024x640.png"),
                                                           {"type": "text", "text": "How do these two images differ? Answer in two sentences."}]}]),
        ("img_long", "image", [{"role": "user", "content": [{"type": "text", "text": long_text + "\n\nNow look at this image."},
                                                            img("shapes_512x384.png"),
                                                            {"type": "text", "text": "Which shapes are in the image, and what does the text in it say?"}]}]),
    ]


def post(url, body, timeout=600):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def run(url, out, only=None, max_tokens=160, llama=False):
    res = {}
    for name, kind, msgs in cases():
        if only and kind != only:
            continue
        body = {"messages": msgs, "max_tokens": max_tokens, "temperature": 0, "stream": False,
                "chat_template_kwargs": {"enable_thinking": False}}
        if llama:
            body.update(top_k=1, cache_prompt=False)
        t = time.time()
        try:
            r = post(url.rstrip("/") + "/v1/chat/completions", body)
        except urllib.error.HTTPError as e:
            r = {"error": e.read().decode("utf-8", "replace")}
        dt = time.time() - t
        rec = {"seconds": dt}
        if "error" in r:
            rec["error"] = r["error"]
            print(f"{name:12s} ERROR {r['error']}")
        else:
            rec["text"] = r["choices"][0]["message"]["content"]
            rec["usage"] = r.get("usage")
            rec["timings"] = r.get("timings")
            print(f"{name:12s} {dt:6.1f}s prompt {rec['usage'] and rec['usage']['prompt_tokens']} | {rec['text'][:110]!r}")
        res[name] = rec
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def compare(a, b):
    A, B = json.load(open(a, encoding="utf-8")), json.load(open(b, encoding="utf-8"))
    for k in A:
        if k not in B:
            continue
        ta, tb = A[k].get("text"), B[k].get("text")
        if ta is None or tb is None:
            print(f"{k:12s} missing reply")
            continue
        n = next((i for i, (x, y) in enumerate(zip(ta, tb)) if x != y), min(len(ta), len(tb)))
        same = ta == tb
        print(f"{k:12s} {'SAME' if same else 'differs at char ' + str(n)} ({len(ta)} / {len(tb)} chars)"
              + ("" if same else f"\n   A: {ta[max(0, n - 40):n + 60]!r}\n   B: {tb[max(0, n - 40):n + 60]!r}"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("url", nargs="?")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--only", choices=["text", "image"])
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--llama", action="store_true")
    ap.add_argument("--compare", nargs=2)
    a = ap.parse_args()
    if a.compare:
        compare(*a.compare)
    else:
        run(a.url, a.out, a.only, a.max_tokens, a.llama)
