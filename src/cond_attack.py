"""c[i] = p[i] + h(c[i-1]) + s[i] with unknown table h and candidate stream s.
Remove s, bucket by previous cipher rune, measure IoC (English-shifted ~1.7+)."""
import sys, os
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from collections import defaultdict
from solved import S
from attacks import STREAMS

U = [lp.idx(S[k]) for k in range(7, 16)]


def cond_ioc(seqs, key_of):
    buckets = defaultdict(list)
    for c in seqs:
        for i in range(1, len(c)):
            buckets[key_of(c, i)].append(c[i])
    tot = w = 0
    for b in buckets.values():
        if len(b) >= 15:
            tot += lp.ioc(b) * len(b); w += len(b)
    return tot / w if w else 0


best = []
# periodic keys (unknown keyword, any period) combined with arbitrary h
for P in range(1, 13):
    v = cond_ioc(U, lambda c, i: (c[i - 1], i % P))
    best.append((v, f"periodic P={P} + h(c[-1])"))
# streams
for name, st in STREAMS.items():
    for off in range(0, 200):
        for sign in (1, -1):
            seqs = [[(x - sign * st[off + i]) % 29 for i, x in enumerate(c)] for c in U]
            # bucket on raw previous cipher rune (need original c): rebuild pairs
            buckets = defaultdict(list)
            for c, d in zip(U, seqs):
                for i in range(1, len(c)):
                    buckets[c[i - 1]].append(d[i])
            tot = w = 0
            for b in buckets.values():
                tot += lp.ioc(b) * len(b); w += len(b)
            best.append((tot / w, f"{name} off={off} sign={sign:+d} + h(c[-1])"))
best.sort(reverse=True)
print("top 8 (English-shifted would be ~1.7, random ~1.0):")
for v, t in best[:8]:
    print(f"  {v:.3f}  {t}")
