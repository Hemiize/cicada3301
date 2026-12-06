"""Clause sums: Gematria prime values of the runes between full stops, summed; how often prime?
Solved plaintext (author made many sums prime) vs unsolved ciphertext, with a shuffle null
(runes shuffled inside the section, clause lengths kept)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
def isprime(n):
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 1
    return True

def clauses(text, seps="."):
    out, cur = [], []
    for ch in text:
        if ch in lp.RUNE_IDX:
            cur.append(lp.RUNE_IDX[ch])
        elif ch in seps:
            if cur:
                out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out

P = np.array(lp.PRIME)
rng = np.random.default_rng(5)
tot = [0, 0, 0.0]
print("non-rune characters in the unsolved text:", sorted(set(ch for k in range(7, 16) for ch in S[k] if ch not in lp.RUNE_IDX)))
for k in range(7, 16):
    cl = clauses(S[k])
    sums = [int(P[c].sum()) for c in cl]
    npr = sum(isprime(s) for s in sums)
    flat = np.array([x for c in cl for x in c]); lens = [len(c) for c in cl]
    sim = []
    for _ in range(2000):
        f = rng.permutation(flat); pos = 0; n = 0
        for L in lens:
            n += isprime(int(P[f[pos:pos + L]].sum())); pos += L
        sim.append(n)
    sim = np.array(sim)
    print(f"sec {k}: {len(cl)} clauses, prime sums {npr}; shuffle mean {sim.mean():.2f}, P(>= observed) = {(sim >= npr).mean():.4f}; clause lengths {lens[:14]}")
    tot[0] += len(cl); tot[1] += npr; tot[2] += sim.mean()
print("total", tot)
