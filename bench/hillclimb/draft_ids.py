# Token id lists for the draft head (--draft-ids / server setting draft_ids): the MTP drafts score only these ids.
#
# The vocabulary is in BPE merge order (roughly by frequency) in two parts: the base vocabulary (ids < 151643: ASCII
# up to ~96K, Han from ~64K, mostly 96K-151K) and the extension (151643+: special tokens, then ~35K more ASCII and most
# of Cyrillic, Arabic, Hangul, Thai, kana, ...; European words are spread over all of it). A list = every id below
# --prefix, then the special (added) tokens, then the first --ext ids of the extension (any script), then the first
# --han Han tokens above the prefix (in id order), then the first --per-script tokens of each --scripts script above
# the prefix. --freq FILE (replies collected by freq_corpus.py, JSON lines with "text"): after the special tokens, every
# id the replies use at least --freq-min times, most used first. --draft-vocab N keeps the first N of the list.
# The end tokens (<|im_end|>, <|endoftext|>) are never listed: a drafted end would be fed with whatever drafts follow
# it, so a reply's fed tokens would run past its end and the next turn could not reuse the cached prefix (the server
# compares the fed tokens with the new prompt). Not drafted, an end always comes as the verify pass's own token.
#
#   python draft_ids.py --out ids.txt [--prefix 98304] [--han 16384] [--scripts cyrillic,arabic --per-script 4096]
#                       [--freq replies.jsonl --freq-min 1]
#   python draft_ids.py --coverage ids.txt sample1.txt sample2.txt ...   (share of each text's tokens in the list)
import argparse, collections, json, os, sys
from tokenizers import Tokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'server'))
import settings as cfg  # noqa: E402

TOK = os.path.join(cfg.abspath(cfg.resolve().get('tokenizer')) or '.', 'tokenizer.json')  # the tokenizer setting
END_TOKENS = ('<|im_end|>', '<|endoftext|>')  # stop tokens: never drafted (see above)


def script(s):
    for ch in s:
        o = ord(ch)
        if o < 128:
            continue
        if 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF: return 'han'
        if 0x3040 <= o <= 0x30FF: return 'kana'
        if 0xAC00 <= o <= 0xD7AF or 0x1100 <= o <= 0x11FF: return 'hangul'
        if 0x0400 <= o <= 0x04FF: return 'cyrillic'
        if 0x0600 <= o <= 0x06FF: return 'arabic'
        if 0x0900 <= o <= 0x097F: return 'devanagari'
        if 0x0D80 <= o <= 0x0DFF: return 'sinhala'
        if 0x0E00 <= o <= 0x0E7F: return 'thai'
        if 0x0370 <= o <= 0x03FF: return 'greek'
        if 0x00C0 <= o <= 0x024F: return 'latin-ext'
        return 'other'
    return 'ascii' if s else 'empty'


def build(tok, prefix, han, scripts, per_script, ext=0, ext_start=151643, freq=()):
    n = tok.get_vocab_size()
    ends = {i for i, t in tok.get_added_tokens_decoder().items() if t.content in END_TOKENS}
    special = sorted(i for i in tok.get_added_tokens_decoder().keys() if i not in ends)
    ids = [i for i in range(min(prefix, n)) if i not in ends]
    ids += [i for i in special if i >= prefix]
    have = set(ids)
    ids += [i for i in freq if i not in have and i not in ends]
    have = set(ids)
    ids += [i for i in range(max(prefix, ext_start), min(n, max(prefix, ext_start) + ext)) if i not in have and i not in ends]
    have = set(ids)
    want = {'han': han}
    for s in scripts:
        want[s] = per_script
    got = {k: 0 for k in want}
    for i in range(prefix, n):
        if all(got[k] >= want[k] for k in want):
            break
        if i in have:
            continue
        sc = script(tok.decode([i]))
        if sc in want and got[sc] < want[sc]:
            ids.append(i)
            got[sc] += 1
    return ids, got


def read_ids(path):
    out = []
    for ln in open(path):
        if ln.startswith('#'):
            continue
        for w in ln.replace(',', ' ').split():
            if '-' in w:
                a, b = map(int, w.split('-'))
                out += range(a, b + 1)
            else:
                out.append(int(w))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tokenizer', default=TOK)
    ap.add_argument('--out')
    ap.add_argument('--prefix', type=int, default=98304)
    ap.add_argument('--han', type=int, default=16384)
    ap.add_argument('--scripts', default='')
    ap.add_argument('--per-script', type=int, default=0)
    ap.add_argument('--ext', type=int, default=0, help='first N ids of the extension (151643+), any script')
    ap.add_argument('--freq', help='JSON lines with "text" (freq_corpus.py): add the ids they use, most used first')
    ap.add_argument('--freq-min', type=int, default=1)
    ap.add_argument('--coverage', nargs='+', metavar=('IDS', 'TEXT'))
    a = ap.parse_args()
    tok = Tokenizer.from_file(a.tokenizer)
    if a.coverage:
        lists = {}
        for f in a.coverage:
            if f.endswith('.ids') or f.endswith('.idlist'):
                lists[f] = set(read_ids(f))
        texts = [f for f in a.coverage if f not in lists]
        print(f'{"text":28s}{"tokens":>8s}' + ''.join(f'{f[-24:]:>26s}' for f in lists))
        for t in texts:
            enc = tok.encode(open(t, encoding='utf-8').read()).ids
            print(f'{t[-28:]:28s}{len(enc):8d}' + ''.join(
                f'{100.0 * sum(1 for i in enc if i in L) / max(1, len(enc)):25.1f}%' for L in lists.values()))
        return
    scripts = [s for s in a.scripts.split(',') if s]
    freq = []
    if a.freq:
        cnt = collections.Counter()
        for ln in open(a.freq, encoding='utf-8'):
            if ln.strip():
                cnt.update(tok.encode(json.loads(ln)['text'], add_special_tokens=False).ids)
        freq = [i for i, c in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0])) if c >= a.freq_min]
        print(f'{a.freq}: {sum(cnt.values())} tokens, {len(cnt)} distinct ids, {len(freq)} used >= {a.freq_min} times',
              file=sys.stderr)
    ids, got = build(tok, a.prefix, a.han, scripts, a.per_script, a.ext, freq=freq)
    # runs of consecutive ids as "a-b" (the engine reads both forms; '#' starts a comment line)
    parts, k = [], 0
    while k < len(ids):
        j = k
        while j + 1 < len(ids) and ids[j + 1] == ids[j] + 1:
            j += 1
        parts.append(f'{ids[k]}-{ids[j]}' if j - k >= 2 else ' '.join(map(str, ids[k:j + 1])))
        k = j + 1
    head = (f'# draft ids ({len(ids)}): bench/hillclimb/draft_ids.py --prefix {a.prefix} --ext {a.ext} --han {a.han}'
            + (f' --scripts {a.scripts} --per-script {a.per_script}' if scripts else '')
            + (f' --freq {a.freq} --freq-min {a.freq_min}' if a.freq else ''))
    lines, cur = [], ''
    for p in parts:
        if cur and len(cur) + len(p) + 1 > 100:
            lines.append(cur)
            cur = ''
        cur = (cur + ' ' + p) if cur else p
    lines.append(cur)
    open(a.out, 'w', newline='\n').write(head + '\n' + '\n'.join(lines) + '\n')
    print(f'{len(ids)} ids: prefix {a.prefix}, ext {a.ext}, ' + ', '.join(f'{k} {v}' for k, v in got.items()) + f', max id {max(ids)}',
          file=sys.stderr)


if __name__ == '__main__':
    main()
