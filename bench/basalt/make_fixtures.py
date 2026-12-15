"""Basalt's three decode fixtures (github.com/jesdga95/basalt, data/bench) as comma-separated token ids for
modelator.exe --tokens-file.

The prompts are Basalt's, rendered with the template Basalt uses for its fixtures (a user turn and an empty think
block, no system turn), so both engines read the same ids:

    <|im_start|>user\\n{text}<|im_end|>\\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n

Usage: python bench/basalt/make_fixtures.py TOKENIZER_DIR [--check BASALT_IDS_DIR]
    TOKENIZER_DIR     folder with tokenizer.json (the 'tokenizer' setting)
    --check DIR       compare with Basalt's {conv,struct,prose}.ids (comma or space separated); exit 1 on a mismatch
Writes bench/basalt/{conv,struct,prose}.ids, and code.ids (our own code-writing prompt, same template).
"""
import os
import sys

from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPTS = {
    # Basalt's bench_main.cpp: conv and prose are sampled there (temperature 0.6, 1,200 tokens), struct is greedy
    # (up to 8,192 tokens). modelator's CLI decodes greedily, so only struct is the same task on both engines.
    "conv": "Explain how a B-tree differs from an LSM tree, with a worked example of each. About 600 words.",
    "struct": 'Output a JSON array of 200 objects, no prose, no fence. Keys in order: "id" (1..200), "name" '
              '("item_"+id), "category" (cycle alpha,beta,gamma,delta), "value" (id*7), "active" (true if id even), '
              '"tags" (["t1","t2"]). Start with [ end with ].',
    "prose": "Write an essay on the Odyssey.",
}
# our own fixtures in the same template (Basalt has no code fixture); not part of --check
OWN = {
    # the code prompt of bench/mtp/make_prompts.py
    "code": "Write a Python module that implements an LRU cache class with get, put and delete methods, type hints, "
            "docstrings, and a set of pytest unit tests covering eviction order and capacity edge cases.",
}
TEMPLATE = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def main():
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    tok = Tokenizer.from_file(os.path.join(args[0], "tokenizer.json"))
    check = args[args.index("--check") + 1] if "--check" in args else None
    bad = 0
    for name, text in {**PROMPTS, **OWN}.items():
        ids = tok.encode(TEMPLATE.format(text), add_special_tokens=False).ids
        with open(os.path.join(HERE, name + ".ids"), "w", newline="\n") as f:
            f.write(",".join(map(str, ids)) + "\n")
        msg = f"{name}: {len(ids)} ids"
        if check and name in PROMPTS:
            theirs = [int(x) for x in open(os.path.join(check, name + ".ids")).read().replace(",", " ").split()]
            same = theirs == ids
            bad += not same
            msg += ", same as Basalt's" if same else f", DIFFERENT from Basalt's ({len(theirs)} ids)"
        print(msg)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
