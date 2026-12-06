"""Like reject_attack, but the unencrypted 'interrupter' rune may be any of the 29 runes."""
import sys, os
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import CANON, word_spans, S
from attacks import STREAMS
N, LIMIT = 29, 80

def decode(c, word_end, key, sign, intr):
    states = {0: (0, [])}
    for i, x in enumerate(c):
        nxt = {}
        for j, (sc, pl) in states.items():
            opts = [(j + 1, (x - sign * key[j]) % N)]
            if x == intr:
                opts.append((j, intr))
            for nj, pv in opts:
                npl = pl + [pv]; nsc = sc
                if i in word_end:
                    a = word_end[i]
                    w = lp.to_latin(npl[a:i + 1]).replace("ING", "NG")
                    if i + 1 - a >= 2 and w in CANON:
                        nsc += i + 1 - a
                if nj not in nxt or nsc > nxt[nj][0]:
                    nxt[nj] = (nsc, npl)
        states = dict(sorted(nxt.items(), key=lambda kv: -kv[1][0])[:6])
    return max(states.values(), key=lambda v: v[0])

pages = [(k, j, pg) for k in [16] + list(range(7, 16)) for j, pg in enumerate(S[k].split("%")) if len(lp.idx(pg)) > 20]
for k, jpg, pg in pages:
    c = lp.idx(pg)[:LIMIT]
    spans = [(a, b) for a, b in word_spans(pg) if b <= len(c)]
    word_end = {b - 1: a for a, b in spans}; tot = sum(b - a for a, b in spans)
    best = (0, "")
    for name in ("primes", "primes-1 (totient)", "phi(n)"):
        st = STREAMS[name]
        for off in range(0, 60):
            key = st[off:off + LIMIT + 5]
            for sign in (1, -1):
                for intr in range(N):
                    sc, pl = decode(c, word_end, key, sign, intr)
                    if sc > best[0]:
                        best = (sc, f"{name} off={off} sign={sign:+d} interrupter={lp.LAT[intr]}: " + " ".join(lp.to_latin(pl[a:b]) for a, b in spans)[:90])
    print(f"sec {k:2d} page {jpg:2d}: {best[0]:3d}/{tot} = {best[0]/max(1,tot):.0%}  {best[1]}"); sys.stdout.flush()
