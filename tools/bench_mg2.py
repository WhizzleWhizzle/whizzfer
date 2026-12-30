#!/usr/bin/env python3
"""Multi-prompt speed & accuracy benchmark harness for Whizzfer mg2."""
import subprocess
import sys
import tokenizers

TOK_PATH = r"F:\LLM\ember-glimmer-1.5-30b\tokenizer.json"

PROMPTS = {
    "python": "Write a complete, production-ready Python LRU cache class using a doubly linked list and hash map, with type hints, thread safety via RLock, and unit tests.",
    "threejs": "Write a complete single-file HTML/JavaScript Three.js scene showing a rotating solar system with Sun, Earth, Moon, starfield, orbit controls, and procedural textures.",
    "math": "Prove that for every integer n >= 1, the sum of the first n cubes equals the square of the sum of the first n positive integers, then use it to compute sum_{k=1}^{20} k^3.",
    "rust": "Implement a lock-free single-producer single-consumer (SPSC) ring buffer in safe/minimal-unsafe Rust using AtomicUsize with Acquire/Release ordering, cache-line padding, and comprehensive unit tests.",
    "reasoning": "Three switches outside a closed room control three light bulbs inside. You may flip switches however you like, then enter the room only once. Explain how to determine which switch controls which bulb, and generalize the strategy if there are 4 switches and 4 bulbs.",
    "refactor": (
        "Here is an existing Python service module:\n```python\n"
        "class OrderProcessor:\n"
        "    def __init__(self, db_client, cache_client, logger):\n"
        "        self.db_client = db_client\n"
        "        self.cache_client = cache_client\n"
        "        self.logger = logger\n\n"
        "    def process_order(self, order_id: str, user_id: str, items: list[dict]) -> dict:\n"
        "        self.logger.info(f'Processing order {order_id} for user {user_id}')\n"
        "        cached = self.cache_client.get(f'order:{order_id}')\n"
        "        if cached is not None:\n"
        "            return cached\n"
        "        total = sum(item['price'] * item['qty'] for item in items)\n"
        "        record = {'order_id': order_id, 'user_id': user_id, 'items': items, 'total': total, 'status': 'confirmed'}\n"
        "        self.db_client.insert('orders', record)\n"
        "        self.cache_client.set(f'order:{order_id}', record, ttl=300)\n"
        "        return record\n```\n"
        "Refactor OrderProcessor to add async support (AsyncOrderProcessor) preserving all method signatures, logging, caching, validation, and adding cancel_order and refund_order."
    ),
}


def build_prompt(user_msg: str, effort: int = 8, direct: bool = False) -> str:
    s = (
        "<|begin_of_text|><|start|>system<|message|>"
        f"Reasoning strength: {effort}.<|eot|>"
        f"<|start|>user<|message|>{user_msg}<|eot|>"
        "<|start|>assistant"
    )
    if direct:
        s += " to=user<|message|>"
    return s


def main():
    tok = tokenizers.Tokenizer.from_file(TOK_PATH)
    key = sys.argv[1] if len(sys.argv) > 1 else "python"
    raw_extra = sys.argv[2:]
    quiet = False
    direct = False
    effort = 8
    extra = []
    i = 0
    while i < len(raw_extra):
        if raw_extra[i] == "--quiet":
            quiet = True
            i += 1
        elif raw_extra[i] == "--direct":
            direct = True
            i += 1
        elif raw_extra[i] == "--effort" and i + 1 < len(raw_extra):
            effort = int(raw_extra[i + 1])
            i += 2
        else:
            extra.append(raw_extra[i])
            i += 1
    msg = PROMPTS.get(key, key)
    full = build_prompt(msg, effort=effort, direct=direct)
    ids = tok.encode(full, add_special_tokens=False).ids
    ids_str = ",".join(map(str, ids))
    cmd = [
        r"d:\Repos\modelator\build_mg2\mg2.exe",
        "--model", r"F:\LLM\ember-glimmer-1.5-30b",
        "--draft", r"F:\LLM\mg-assistant-exl3-2.8bpw",
        "--tokens", ids_str,
    ] + extra
    print(f"[bench_mg2] prompt={key} ({len(ids)} tok) args={' '.join(extra)}", file=sys.stderr)
    p = subprocess.run(cmd, stdout=subprocess.PIPE, text=True)
    if not quiet:
        for line in p.stdout.splitlines():
            if "_IDS:" in line:
                tag, rest = line.split(":", 1)
                out_ids = [int(x) for x in rest.split(",") if x.strip()]
                text = tok.decode(out_ids, skip_special_tokens=False)
                print(f"\n=== {tag} ({len(out_ids)} tok) ===\n{text[:1200]}\n")
    sys.exit(p.returncode)


if __name__ == "__main__":
    main()
