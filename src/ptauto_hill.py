"""Plaintext autokey with an arbitrary 29-entry table h: c[i] = p[i] + h(p[i-1]).
Hill-climb h with an English rune-trigram model. Run on a synthetic control first."""
import sys, os, math, random
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
from fingerprint import english_corpus
from collections import Counter

N = 29
corpus = english_corpus(60000)
tri = Counter(zip(corpus, corpus[1:], corpus[2:]))
bi = Counter(zip(corpus, corpus[1:]))
LOG = {}
for a in range(N):
    for b in range(N):
        tb = bi[(a, b)] + 0.5 * N
        for c in range(N):
            LOG[(a, b, c)] = math.log((tri[(a, b, c)] + 0.5) / tb)


def decrypt(c, h, start):
    out, prev = [], start
    for x in c:
        y = (x - h[prev]) % N
        out.append(y); prev = y
    return out


def score(p):
    return sum(LOG[t] for t in zip(p, p[1:], p[2:])) / max(1, len(p) - 2)


def climb(c, restarts=8, iters=3000, seed=0):
    rnd = random.Random(seed)
    best_all = (-1e9, None, None)
    for r in range(restarts):
        h = [rnd.randrange(N) for _ in range(N)]
        start = rnd.randrange(N)
        cur = score(decrypt(c, h, start))
        for it in range(iters):
            h2 = h[:]
            h2[rnd.randrange(N)] = rnd.randrange(N)
            s2 = rnd.randrange(N) if rnd.random() < 0.05 else start
            sc = score(decrypt(c, h2, s2))
            if sc >= cur:
                h, start, cur = h2, s2, sc
        if cur > best_all[0]:
            best_all = (cur, h, start)
    return best_all


if __name__ == "__main__":
    eng_ref = score(corpus[30000:31000])
    rnd_ref = score([random.randrange(N) for _ in range(1000)])
    print(f"reference trigram score: English {eng_ref:.3f}, random {rnd_ref:.3f}")
    # control
    p = english_corpus(61000)[60000:61000] or corpus[:1000]
    hh = [random.Random(7).randrange(N) for _ in range(N)]
    c, prev = [], 5
    for y in p:
        c.append((y + hh[prev]) % N); prev = y
    sc, h, st = climb(c, restarts=4)
    pt = decrypt(c, h, st)
    print(f"control: score {sc:.3f}, recovered {sum(a == b for a, b in zip(pt, p))/len(p):.0%} of plaintext: {lp.to_latin(pt[:60])}")
    for k in range(7, 16):
        c = lp.idx(S[k])[:800]
        sc, h, st = climb(c)
        print(f"sec {k:2d}: score {sc:.3f}  {lp.to_latin(decrypt(c, h, st)[:60])}")
        sys.stdout.flush()
