#!/usr/bin/env python3
"""Quick tokenizer wrapper to run build_mg2/mg2.exe on text prompts and decode output IDs."""
import subprocess
import sys
import tokenizers

TOK_PATH = r"F:\LLM\ember-glimmer-1.5-30b\tokenizer.json"

def build_prompt(user_msg: str, effort: int = 8) -> str:
    return (
        "<|begin_of_text|><|start|>system<|message|>"
        f"Reasoning strength: {effort}.<|eot|>"
        f"<|start|>user<|message|>{user_msg}<|eot|>"
        "<|start|>assistant"
    )

def main():
    tok = tokenizers.Tokenizer.from_file(TOK_PATH)
    prompt_txt = sys.argv[1] if len(sys.argv) > 1 else "Write a Python function to compute the nth Fibonacci number iteratively with type hints and docstring."
    extra = sys.argv[2:]
    full = build_prompt(prompt_txt, effort=8)
    ids = tok.encode(full, add_special_tokens=False).ids
    ids_str = ",".join(map(str, ids))
    cmd = [r"d:\Repos\modelator\build_mg2\mg2.exe", "--model", r"F:\LLM\ember-glimmer-1.5-30b", "--tokens", ids_str] + extra
    print("CMD:", " ".join(cmd[:6]), f"(prompt={len(ids)} tok)", " ".join(extra), file=sys.stderr)
    p = subprocess.run(cmd, capture_output=True, text=True)
    sys.stderr.write(p.stderr)
    for line in p.stdout.splitlines():
        if "_IDS:" in line:
            tag, rest = line.split(":", 1)
            out_ids = [int(x) for x in rest.split(",") if x.strip()]
            text = tok.decode(out_ids, skip_special_tokens=False)
            print(f"\n=== {tag} ({len(out_ids)} tok) ===\n{text}\n")
    sys.exit(p.returncode)

if __name__ == "__main__":
    main()
