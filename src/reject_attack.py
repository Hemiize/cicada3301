"""Attack the fitted family: math key stream + 'skip key if the cipher rune would
repeat the previous one' + 'plaintext F unencrypted'. Exact DP per page prefix."""
import sys, os
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import CANON, word_spans, S
from attacks import STREAMS

N = 29
NAMES = ["primes", "primes-1 (totient)", "primes+1", "phi(n)", "n", "fibonacci", "3301^n",
         "1033^n", "pi digits", "e digits", "prime gaps", "n^2"]
LIMIT = 90


def decode(c, word_end, key, sign):
    """DP over positions; state = key index j. Returns best (score, plaintext)."""
    states = {0: (0, [], 0)}  # j -> (score, plain, wordstart-score helper)
    for i, x in enumerate(c):
        nxt = {}
        for j, (sc, pl, _) in states.items():
            opts = [(j + 1, (x - sign * key[j]) % N)]
            if x == 0:
                opts.append((j, 0))  # plaintext F, key not used
            if i > 0:
                pb = (c[i - 1] - sign * key[j]) % N
                if (x - sign * key[j + 1]) % N == pb:
                    opts.append((j + 2, pb))  # encryptor skipped a key value
            for nj, pv in opts:
                npl = pl + [pv]
                nsc = sc
                if i in word_end:
                    a = word_end[i]
                    w = lp.to_latin(npl[a:i + 1]).replace("ING", "NG")
                    if i + 1 - a >= 2 and w in CANON:
                        nsc += i + 1 - a
                if nj not in nxt or nsc > nxt[nj][0]:
                    nxt[nj] = (nsc, npl, 0)
        # beam
        states = dict(sorted(nxt.items(), key=lambda kv: -kv[1][0])[:6])
    return max(states.values(), key=lambda v: v[0])[:2]


pages = []
for k in [16] + list(range(7, 16)):
    for j, pg in enumerate(S[k].split("%")):
        if len(lp.idx(pg)) > 20:
            pages.append((k, j, pg))

if __name__ == "__main__":
    for k, jpg, pg in pages:
        c = lp.idx(pg)[:LIMIT]
        spans = [(a, b) for a, b in word_spans(pg) if b <= len(c)]
        word_end = {b - 1: a for a, b in spans}
        tot = sum(b - a for a, b in spans)
        best = (0, "")
        for name in NAMES:
            st = STREAMS[name]
            for off in range(0, 120):
                key = st[off:off + 2 * LIMIT + 5]
                for sign in (1, -1):
                    sc, pl = decode(c, word_end, key, sign)
                    if sc > best[0]:
                        best = (sc, f"{name} off={off} sign={sign:+d}: " + " ".join(lp.to_latin(pl[a:b]) for a, b in spans)[:110])
        print(f"sec {k:2d} page {jpg:2d}: {best[0]:3d}/{tot} = {best[0]/max(1,tot):.0%}  {best[1]}")
        sys.stdout.flush()
