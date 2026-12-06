"""Reproduce every known Liber Primus decryption from the raw runes."""
import sys, os, re
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from words import WORDS

S = lp.sections()
F = 0
CANON = {w.replace("ING", "NG") for w in WORDS}


def word_spans(text):
    """List of (start, end) rune-index spans, one per word."""
    spans, pos, cur = [], 0, None
    for ch in text:
        if ch in lp.RUNE_IDX:
            if cur is None:
                cur = pos
            pos += 1
        elif ch in "/%" or ch == chr(10):
            continue                      # line ends and page marks do not end a word (fixed 2026-12-06)
        else:
            if cur is not None:
                spans.append((cur, pos)); cur = None
    if cur is not None:
        spans.append((cur, pos))
    return spans


def word_score(p, spans, lo=0, hi=None):
    hi = len(p) if hi is None else hi
    s = 0
    for a, b in spans:
        if b <= lo or a >= hi:
            continue
        w = lp.to_latin(p[a:b]).replace("ING", "NG")
        if w in CANON:
            s += len(w)
    return s


def find_skips(c, spans, keyfn):
    """Exact Viterbi over word spans. State = number of skipped Fs so far.
    keyfn(j) gives the key value for the j-th encrypted rune."""
    from itertools import combinations
    best = {0: (0, [])}  # skipcount -> (score, skips)
    prev_end = 0
    for a, b in spans + [(len(c), len(c))]:
        # runes between words (none in practice) are handled as part of the next word
        a = prev_end
        prev_end = b
        fpos = [i for i in range(a, b) if c[i] == F]
        nxt = {}
        for s, (sc, sk) in best.items():
            for r in range(len(fpos) + 1):
                for sub in combinations(fpos, r):
                    sub = set(sub)
                    out, ss = [], s
                    for i in range(a, b):
                        if i in sub:
                            out.append(F); ss += 1
                        else:
                            out.append((c[i] - keyfn(i - ss)) % 29)
                    w = lp.to_latin(out).replace("ING", "NG")
                    gain = len(w) if w in CANON else 0
                    cand = (sc + gain, sk + sorted(sub))
                    if ss not in nxt or cand[0] > nxt[ss][0]:
                        nxt[ss] = cand
        best = nxt
    return max(best.values())[1]


RECIPES = {
    0: ("atbash", lambda c, s: lp.atbash(c)),
    1: ("vigenere key DIVINITY; plaintext F unencrypted",
        lambda c, s: lp.vigenere(c, lp.word_key("DIUINITY"), s)),
    2: ("plaintext", lambda c, s: c),
    3: ("atbash + shift (searched)", None),
    4: ("plaintext", lambda c, s: c),
    5: ("vigenere key FIRFUMFERENFE; plaintext F unencrypted",
        lambda c, s: lp.vigenere(c, lp.word_key("FIRFUMFERENFE"), s)),
    6: ("plaintext", lambda c, s: c),
    16: ("prime totient stream phi(p)=p-1; plaintext F unencrypted",
         lambda c, s: lp.totient_prime_stream(c, s)),
    17: ("plaintext", lambda c, s: c),
}


_PR = lp.primes(4000)
_K1, _K5 = lp.word_key("DIUINITY"), lp.word_key("FIRFUMFERENFE")
KEYFN = {
    1: lambda j: _K1[j % len(_K1)],
    5: lambda j: _K5[j % len(_K5)],
    16: lambda j: _PR[j] - 1,
}


def solve_section3(c, spans):
    best = None
    for order in ("atbash-then-shift", "shift-then-atbash"):
        for k in range(29):
            for sign in (1, -1):
                if order == "atbash-then-shift":
                    p = [(x + sign * k) % 29 for x in lp.atbash(c)]
                else:
                    p = lp.atbash([(x + sign * k) % 29 for x in c])
                sc = word_score(p, spans)
                if best is None or sc > best[0]:
                    best = (sc, order, k * sign, p)
    return best


def run():
    results = {}
    for k, (name, fn) in RECIPES.items():
        c = lp.idx(S[k])
        spans = word_spans(S[k])
        skips = []
        if fn is None:
            sc, order, kk, p = solve_section3(c, spans)
            name = f"{order}, shift {kk:+d}"
        else:
            if "unencrypted" in name:
                skips = find_skips(c, spans, KEYFN[k])
            p = fn(c, skips)
        total = sum(b - a for a, b in spans)
        hit = word_score(p, spans)
        results[k] = (name, skips, lp.render(S[k], p), hit / max(1, total))
    return results


if __name__ == "__main__":
    for k, (name, skips, text, cov) in run().items():
        print(f"=== section {k}: {name}; F-skips at {skips}; dictionary coverage {cov:.0%}")
        print(text)
        print()
