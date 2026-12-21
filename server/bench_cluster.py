"""Head-to-head benchmark harness for Whizzfer Cluster vs. raw mlx.launch / OpenAI servers.

Measures TTFT (ms), prompt prefill speed (tok/s), decode speed (tok/s), end-to-end latency,
and reported peak memory across identical prompts/contexts, outputting a structured JSON
report and Markdown comparison table.

Usage:
  .venv/bin/python3 server/bench_cluster.py \\
    --target whizzfer=http://127.0.0.1:8092/v1 \\
    --model my-cluster-dep \\
    --prompt-tokens 512 --max-tokens 128 --runs 3
"""
import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request


def _make_prompt(approx_tokens: int) -> str:
    base = (
        "Summarize the architectural trade-offs between tensor parallelism over Thunderbolt 5 RDMA "
        "and asymmetric pipeline parallelism across Apple Silicon unified memory pools. "
    )
    reps = max(1, (approx_tokens * 4) // len(base))
    return (base * reps) + "\nProvide a concise technical breakdown with bullet points."


def _stream_chat_completion(base_url: str, model: str, prompt: str, max_tokens: int, api_key: str = "", timeout_s: float = 180.0) -> dict:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    t0 = time.perf_counter()
    t_first = None
    chunks = 0
    out_chars = 0
    usage = {}

    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                evt = json.loads(body)
            except json.JSONDecodeError:
                continue
            if isinstance(evt.get("usage"), dict):
                usage = evt["usage"]
            choices = evt.get("choices") or []
            if choices:
                delta = (choices[0].get("delta") or {})
                txt = delta.get("content") or delta.get("reasoning_content") or ""
                if txt:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks += 1
                    out_chars += len(txt)

    t_end = time.perf_counter()
    total_s = max(t_end - t0, 1e-6)
    ttft_s = (t_first - t0) if t_first is not None else total_s
    gen_s = max((t_end - t_first) if t_first is not None else 1e-6, 1e-6)

    prompt_toks = int(usage.get("prompt_tokens") or max(1, len(prompt) // 4))
    comp_toks = int(usage.get("completion_tokens") or max(chunks, out_chars // 4))
    decode_tps = (comp_toks - 1) / gen_s if comp_toks > 1 else comp_toks / gen_s
    prefill_tps = prompt_toks / max(ttft_s, 1e-6)

    return {
        "ttft_ms": round(ttft_s * 1000.0, 2),
        "total_s": round(total_s, 3),
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "prefill_tps": round(prefill_tps, 2),
        "decode_tps": round(decode_tps, 2),
    }


def _probe_status(base_url: str) -> dict:
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    for path in ("/api/status", "/api/cluster", "/health"):
        try:
            with urllib.request.urlopen(root + path, timeout=3.0) as resp:
                return json.loads(resp.read().decode("utf-8", errors="replace"))
        except Exception:
            continue
    return {}


def benchmark_target(name: str, base_url: str, model: str, prompt: str, max_tokens: int, runs: int, warmup: int, api_key: str) -> dict:
    for _ in range(warmup):
        _stream_chat_completion(base_url, model, "Reply with the word OK.", 8, api_key=api_key)

    samples = []
    for _ in range(runs):
        samples.append(_stream_chat_completion(base_url, model, prompt, max_tokens, api_key=api_key))

    status = _probe_status(base_url)
    return {
        "name": name,
        "url": base_url,
        "model": model,
        "runs": samples,
        "median_ttft_ms": round(statistics.median(s["ttft_ms"] for s in samples), 2),
        "median_prefill_tps": round(statistics.median(s["prefill_tps"] for s in samples), 2),
        "median_decode_tps": round(statistics.median(s["decode_tps"] for s in samples), 2),
        "status": status,
    }


def format_markdown_table(results: list[dict]) -> str:
    lines = [
        "| Target | Median TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Rel. Decode |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    base_tps = results[0]["median_decode_tps"] if results and results[0]["median_decode_tps"] > 0 else 1.0
    for r in results:
        rel = r["median_decode_tps"] / base_tps
        lines.append(
            f"| {r['name']} | {r['median_ttft_ms']:.1f} | {r['median_prefill_tps']:.1f} | "
            f"{r['median_decode_tps']:.2f} | {rel:.2f}x |"
        )
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Benchmark Whizzfer Cluster against mlx.launch / exo / OpenAI endpoints")
    ap.add_argument("--target", action="append", required=True, help="Target spec name=http://host:port/v1 (repeatable)")
    ap.add_argument("--model", required=True, help="Model or deployment name")
    ap.add_argument("--prompt-tokens", type=int, default=512, help="Approximate prompt length in tokens")
    ap.add_argument("--max-tokens", type=int, default=128, help="Max output tokens per run")
    ap.add_argument("--runs", type=int, default=3, help="Measured runs per target")
    ap.add_argument("--warmup", type=int, default=1, help="Warmup runs per target")
    ap.add_argument("--api-key", default="", help="Optional Bearer API key")
    ap.add_argument("--json-out", default="", help="Optional path to write JSON benchmark report")
    args = ap.parse_args(argv)

    prompt = _make_prompt(args.prompt_tokens)
    results = []
    for spec in args.target:
        if "=" in spec:
            name, url = spec.split("=", 1)
        else:
            name, url = spec, spec
        try:
            res = benchmark_target(name, url, args.model, prompt, args.max_tokens, args.runs, args.warmup, args.api_key)
            results.append(res)
        except Exception as exc:
            print(f"[ERROR] target {name} ({url}) failed: {exc}", file=sys.stderr)
            return 1

    print(format_markdown_table(results))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump({"prompt_tokens": args.prompt_tokens, "max_tokens": args.max_tokens, "results": results}, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
