"""If the first rune of an odd-sum word were key + g(length) with a key that never repeats
inside five words, two odd-sum words of lengths L and L' would never differ by g(L') - g(L):
a hole in the histogram of first-rune differences for every pair of lengths, at 0 for equal
lengths.  (1) histogram of (later first rune - earlier first rune) mod 29 by length difference
-3..+3, odd-odd pairs up to five words apart; smallest cell and its Poisson chance.
(2) by ordered length pair (L, L') for L, L' in 1..8: smallest cell, expected cell, and the
total number of empty cells against the permutation null.
(3) the same with other relations instead of the difference: sum, and the pair itself for a
general (non-additive) tableau: the number of distinct (earlier rune, later rune) pairs that
never occur is compared with the permutation null, for equal lengths and for each length
difference.
(4) the same three for even-even pairs as a comparison."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
N = 29; K = 5
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); ws = np.add.reduceat(c, first); beta = ws % 2
f0 = c[first]
rng = np.random.default_rng(9)
groups = {}
for q in range(nw): groups.setdefault((beta[q], L[q]), []).append(q)
groups = [np.array(g) for g in groups.values()]


def pairs(cls):
    out = []
    for d in range(1, K + 1):
        a = np.arange(nw - d); b = a + d; m = (beta[a] == cls) & (beta[b] == cls)
        out.append(np.stack([a[m], b[m]], 1))
    return np.concatenate(out)


def hist_by_dl(F, P):
    H = np.zeros((7, N), int)
    dl = L[P[:, 1]] - L[P[:, 0]]; df = (F[P[:, 1]] - F[P[:, 0]]) % N
    for k, d in enumerate(range(-3, 4)):
        H[k] = np.bincount(df[dl == d], minlength=N)
    return H


def empties(F, P):
    """number of empty difference cells over ordered length pairs with at least 40 pairs"""
    la = L[P[:, 0]]; lb = L[P[:, 1]]; df = (F[P[:, 1]] - F[P[:, 0]]) % N; e = 0; mn = []
    for x in range(1, 9):
        for y in range(1, 9):
            m = (la == x) & (lb == y)
            if m.sum() >= 40:
                h = np.bincount(df[m], minlength=N); e += (h == 0).sum(); mn.append((x, y, int(m.sum()), int(h.min()), int(h.argmin())))
    return e, mn


for cls, cname in ((1, "odd-odd"), (0, "even-even")):
    P = pairs(cls); H = hist_by_dl(f0, P)
    print(f"{cname} pairs up to {K} words apart: first-rune difference (later - earlier) mod 29 by length difference")
    nulmin = []
    for _ in range(500):
        p = np.arange(nw)
        for g in groups: p[g] = g[rng.permutation(len(g))]
        nulmin.append(hist_by_dl(f0[p], P).min(1))
    nulmin = np.array(nulmin)
    for k, d in enumerate(range(-3, 4)):
        h = H[k]; print(f"   {d:+d}: n {h.sum():4d}, expected per cell {h.sum() / N:5.1f}, smallest cell {h.min()} at difference {h.argmin()}; smallest cell in permuted texts {nulmin[:, k].mean():.1f} +- {nulmin[:, k].std():.1f}; P(<=) {(nulmin[:, k] <= h.min()).mean():.3f};   chi-square {((h - h.mean()) ** 2 / h.mean()).sum():.1f}")
    e, mn = empties(f0, P); ne = []
    for _ in range(500):
        p = np.arange(nw)
        for g in groups: p[g] = g[rng.permutation(len(g))]
        ne.append(empties(f0[p], P)[0])
    print(f"   by ordered length pair: empty difference cells {e}, permuted {np.mean(ne):.1f} +- {np.std(ne):.1f}")
    print("      " + "  ".join(f"({x},{y}) n {n}: min {m} at {a}" for x, y, n, m, a in mn))
