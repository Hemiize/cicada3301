"""Repeated rune pairs at a fixed distance g: c_i = c_(i+g) and c_(i+1) = c_(i+1+g).
Counted (a) with all four runes inside one word, (b) all other placements.  Expected by
chance: slots / 841.  Null: runes shuffled inside each section (keeps nothing but counts),
and a doubles-preserving null (random text with 81 % of the doubles removed)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
from words2 import word_spans2
N = 29
rng = np.random.default_rng(21)
secs = []
for k in range(7, 16):
    c = np.array(lp.idx(S[k]))
    wid = np.zeros(len(c), dtype=np.int64)
    for n, (a, b) in enumerate(word_spans2(S[k])):
        wid[a:b] = n
    secs.append((k, c, wid))

def count(c, wid, g):
    m = (c[:-g - 1] == c[g:-1]) & (c[1:-g] == c[g + 1:])
    inw = wid[:-g - 1] == wid[g + 1:]
    return int((m & inw).sum()), int(inw.sum()), int((m & ~inw).sum()), int((~inw).sum())

def gen(n):
    x = np.empty(n, dtype=np.int64); x[0] = rng.integers(0, N)
    r = rng.integers(0, N, n); u = rng.random(n); alt = rng.integers(1, N, n)
    for i in range(1, n):
        v = r[i]
        if v == x[i - 1] and u[i] < 0.81:
            v = (v + alt[i]) % N
        x[i] = v
    return x

print(" g   inside one word: found / slots (expected)   elsewhere: found / slots (expected)   random doubles-suppressed text, inside words: mean (max of 200)")
for g in range(2, 13):
    a = b = cc = d = 0
    for k, c, wid in secs:
        x = count(c, wid, g); a += x[0]; b += x[1]; cc += x[2]; d += x[3]
    sim = []
    for _ in range(200):
        s = 0
        for k, c, wid in secs:
            s += count(gen(len(c)), wid, g)[0]
        sim.append(s)
    sim = np.array(sim)
    print(f"{g:2d}   {a:3d} / {b:5d} ({b / 841:5.2f})                          {cc:3d} / {d:5d} ({d / 841:5.2f})                 {sim.mean():.2f} ({sim.max()}), P(>= found) = {np.mean(sim >= a):.3f}")
