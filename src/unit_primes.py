"""Are sums of Gematria prime values over natural units of the unsolved ciphertext prime more
often than chance?  Units: word, clause (full stop), line, page, section.  Null: runes shuffled
inside each section, unit lengths kept.  Also: rune counts per unit prime?"""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S

def isprime(n):
    if n < 2: return False
    i = 2
    while i * i <= n:
        if n % i == 0: return False
        i += 1
    return True
PR = np.array([isprime(i) for i in range(200000)])
P = np.array(lp.PRIME)
rng = np.random.default_rng(9)

def units(text, kind):
    seps = {"word": "-.&", "clause": ".", "line": "/\n", "page": "%"}[kind]
    out, cur = [], 0
    pos = 0
    for ch in text:
        if ch in lp.RUNE_IDX:
            cur += 1
        elif ch in seps or (kind == "word" and ch not in "/\n%"):
            if cur: out.append(cur)
            cur = 0
    if cur: out.append(cur)
    return out

for kind in ("word", "clause", "line", "page"):
    obs = 0; tot = 0; sims = np.zeros(1000); cntprime = 0; exp_cnt = 0
    per = []
    for k in range(7, 16):
        c = np.array(lp.idx(S[k])); L = units(S[k], kind)
        assert sum(L) == len(c), (k, kind, sum(L), len(c))
        cuts = np.cumsum(L)[:-1]
        v = P[c]
        s = np.add.reduceat(v, np.concatenate([[0], cuts]))
        o = int(PR[s].sum()); obs += o; tot += len(L); cntprime += int(PR[np.array(L)].sum())
        sk = np.zeros(1000)
        for r in range(1000):
            sk[r] = PR[np.add.reduceat(rng.permutation(v), np.concatenate([[0], cuts]))].sum()
        sims += sk; per.append((k, len(L), o, round(float(sk.mean()), 1), round(float((sk >= o).mean()), 3)))
    print(f"{kind}: {tot} units, prime sums {obs}, shuffle mean {sims.mean():.1f} sd {sims.std():.1f}, P(>= obs) {np.mean(sims >= obs):.3f}; units with a prime rune count: {cntprime}")
    print("   per section (sec, units, prime, expected, p):", per)
