"""Independent check of the fixed-map hint: if an odd-sum word and the nearest odd-sum word of
the same length before it were related by one map g (same place), then the SECOND nearest would
be related by g applied twice.  Fit g on the rank-1 pairs (assignment problem), score the cells
(x, g(g(x))) on the rank-2 pairs, which are different rune pairs; null: the same fit-and-score
on permuted texts (words permuted among slots of the same parity and length; 500 permutations).
Windows: rank-1 pair within W1 words, rank-2 pair within 2 * W1."""
import sys, os
import numpy as np
from scipy.optimize import linear_sum_assignment
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
N = 29; PAD = -1; M = 10
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); ws = np.add.reduceat(c, first); beta = ws % 2
X = np.full((nw, M), PAD)
for q in range(nw): X[q, :min(L[q], M)] = c[first[q]:first[q] + min(L[q], M)]
rng = np.random.default_rng(41)
groups = {}
for q in range(nw): groups.setdefault((beta[q], L[q]), []).append(q)
groups = [np.array(g) for g in groups.values()]


def pairs(cls, W1):
    P1, P2 = [], []
    for l in np.unique(L):
        ix = np.flatnonzero((beta == cls) & (L == l))
        for i in range(1, len(ix)):
            if ix[i] - ix[i - 1] <= W1: P1.append((ix[i - 1], ix[i]))
            if i >= 2 and ix[i] - ix[i - 2] <= 2 * W1: P2.append((ix[i - 2], ix[i]))
    return np.array(P1), np.array(P2)


def table(Xp, P):
    Tb = np.zeros((N, N))
    for j in range(M):
        a = Xp[P[:, 0], j]; b = Xp[P[:, 1], j]; m = (a != PAD) & (b != PAD); np.add.at(Tb, (a[m], b[m]), 1)
    return Tb


def score(Xp, P1, P2):
    t = table(Xp, P1); np.fill_diagonal(t, -1e6); r, g = linear_sum_assignment(-t)
    B = table(Xp, P2); E = np.outer(B.sum(1), B.sum(0)) / B.sum(); g2 = g[g]
    return B[np.arange(N), g2].sum() - E[np.arange(N), g2].sum(), B[np.arange(N), g].sum() - E[np.arange(N), g].sum()


for cls, cname in ((1, "odd-odd"), (0, "even-even")):
    for W1 in (5, 8, 12):
        P1, P2 = pairs(cls, W1); real = score(X, P1, P2); nul = []
        for _ in range(500):
            p = np.arange(nw)
            for g in groups: p[g] = g[rng.permutation(len(g))]
            nul.append(score(X[p], P1, P2))
        nul = np.array(nul)
        print(f"{cname}, W1 = {W1}: {len(P1)} rank-1 pairs, {len(P2)} rank-2 pairs; excess on g(g(x)) in the rank-2 pairs {real[0]:+.1f} against {nul[:, 0].mean():+.1f} +- {nul[:, 0].std():.1f} (z {(real[0] - nul[:, 0].mean()) / nul[:, 0].std():+.2f});  excess on g(x) itself in the rank-2 pairs {real[1]:+.1f} against {nul[:, 1].mean():+.1f} +- {nul[:, 1].std():.1f} (z {(real[1] - nul[:, 1].mean()) / nul[:, 1].std():+.2f})")
