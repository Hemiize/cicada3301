"""Near-repeats of cipher words and of word pairs.
The pair D-J-U B-E-I stands twice (first sentence of section 13, last two words of section 15).  If that is a
key state meeting the same plaintext twice, partial meetings (all runes but one or two equal) should be
frequent as well.  For every word length L and every pair of words of that length: number of equal places.
Same for neighbouring word pairs with equal length patterns.  Expected: binomial with 1/29 per place."""
import sys, os
from math import comb
from collections import Counter, defaultdict
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
from words2 import word_spans2
N = 29
W = []
for k in range(7, 16):
    r = lp.idx(S[k]); W += [(k, a, tuple(r[a:b])) for a, b in word_spans2(S[k])]
nm = lambda w: "-".join(lp.LAT[x] for x in w)


def agree_hist(items):
    """items: list of equal-length tuples -> histogram of the number of equal places over all pairs"""
    A = np.array(items); h = Counter()
    for i in range(len(A) - 1):
        e = (A[i + 1:] == A[i]).sum(1)
        for v, c in zip(*np.unique(e, return_counts=True)):
            h[int(v)] += int(c)
    return h


print("single words: pairs agreeing in m of L places (found / expected)")
by = defaultdict(list)
for k, a, w in W:
    by[len(w)].append(w)
for L in range(3, 13):
    it = by[L]
    if len(it) < 2:
        continue
    h = agree_hist(it); npairs = len(it) * (len(it) - 1) // 2
    row = []
    for m in range(max(2, L - 3), L + 1):
        ex = npairs * comb(L, m) * (1 / N) ** m * (28 / N) ** (L - m)
        row.append(f"{m}/{L}: {h.get(m, 0)} / {ex:.2f}")
    print(f"  L{L} ({len(it)} words): " + "   ".join(row))
print("neighbouring word pairs with the same two lengths: pairs agreeing in m of n places")
byp = defaultdict(list)
for i in range(len(W) - 1):
    if W[i][0] == W[i + 1][0]:
        byp[(len(W[i][2]), len(W[i + 1][2]))].append((W[i][2] + W[i + 1][2], i))
tot = Counter(); totex = Counter(); best = []
for (L1, L2), it in byp.items():
    n = L1 + L2
    if n < 4 or len(it) < 2:
        continue
    A = np.array([x[0] for x in it]); npairs = len(it) * (len(it) - 1) // 2
    for i in range(len(A) - 1):
        e = (A[i + 1:] == A[i]).sum(1)
        for j in np.flatnonzero(e >= n - 2):
            if e[j] >= max(4, n - 1):
                best.append((int(e[j]), n, it[i][1], it[i + 1 + j][1]))
        for v, c in zip(*np.unique(n - e, return_counts=True)):
            tot[(n, int(v))] += int(c)
    for miss in range(0, 3):
        totex[(n, miss)] += npairs * comb(n, miss) * (28 / N) ** miss * (1 / N) ** (n - miss)
for n in range(4, 13):
    print(f"  {n} runes: " + "   ".join(f"{miss} off: {tot.get((n, miss), 0)} / {totex.get((n, miss), 0):.2f}" for miss in range(3)))
print("closest neighbouring-pair repeats:")
for e, n, i, j in sorted(best, reverse=True)[:15]:
    print(f"  {e} of {n}: sec {W[i][0]} {nm(W[i][2])} {nm(W[i + 1][2])}   |   sec {W[j][0]} {nm(W[j][2])} {nm(W[j + 1][2])}")
