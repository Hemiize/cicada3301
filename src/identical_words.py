"""Identical printed words by kind of word and distance.  If nearby even-sum words share their alphabets,
common plaintext words would come out as identical cipher words more often than chance, and close together.
Null: random runes with the doubles deficit in the real layout (parity then follows from the runes).
Output: identical_words.txt"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, lp, cumsum_key as CK
from collections import defaultdict
rng = np.random.default_rng(8)
Ly = CK.layout(); c = Ly["c"].astype(int); n = len(c); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; NW = len(L)


def pairs(x):
    d = defaultdict(list)
    for k in range(NW):
        if L[k] >= 2:
            d[tuple(x[first[k]:first[k] + L[k]])].append(k)
    out = []
    for key, ks in d.items():
        for a in range(len(ks)):
            for b in range(a + 1, len(ks)):
                out.append((len(key), sum(key) % 2, ks[b] - ks[a], ks[a], ks[b], key))
    return out


def tally(pr):
    t = {}
    for l in (2, 3, 4):
        for par in (0, 1):
            sel = [p for p in pr if (p[0] == l if l < 4 else p[0] >= 4) and p[1] == par]
            t[(l, par)] = (len(sel), sum(1 for p in sel if p[2] <= 10), sum(1 for p in sel if p[2] <= 50))
    return t


def null_text():
    x = np.empty(n, int); x[0] = rng.integers(29)
    for i in range(1, n):
        v = rng.integers(29)
        if v == x[i - 1] and rng.random() < 0.81:
            v = rng.integers(29)
        x[i] = v
    return x


real = pairs(c); T = tally(real)
sims = [tally(pairs(null_text())) for _ in range(400)]
print("identical word pairs: length, kind | all pairs | at most 10 words apart | at most 50 apart   (random texts mean +- sd)")
for key in sorted(T):
    l, par = key
    s = np.array([sm[key] for sm in sims])
    print(f"  L{'>=4' if l == 4 else '=' + str(l)} {'even-sum' if par == 0 else 'odd-sum '}: "
          + " | ".join(f"{T[key][i]} ({s[:, i].mean():.1f} +- {s[:, i].std():.1f}, z {(T[key][i] - s[:, i].mean()) / max(s[:, i].std(), 1e-9):+.1f})" for i in range(3)))
print("\nidentical words of three or more runes:")
for l, par, gap, a, b, key in sorted(real, key=lambda p: (-p[0], p[2])):
    if l >= 3:
        print(f"  {'-'.join(lp.LAT[v] for v in key):14s} L{l} {'even' if par == 0 else 'odd '} words {a} and {b} (gap {gap})")
