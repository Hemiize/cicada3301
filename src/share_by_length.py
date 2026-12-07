"""Sharing between nearby even-sum words (up to six even-sum words apart) by the lengths of the
two words: equal lengths against different lengths, by the difference, and by the shorter
length.  Agreements at the same place counted from the start (places 0-4), and for pairs of
equal length also at the last place.  Null: even-sum words permuted among even-sum slots of the
same length."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
N = 29; rng = np.random.default_rng(101); M = 5; PAD = -1; K = 6
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); ws = np.add.reduceat(c, first); beta = ws % 2
X = np.full((nw, M), PAD)
for k in range(nw): X[k, :min(L[k], M)] = c[first[k]:first[k] + min(L[k], M)]
lastr = c[first + L - 1]


def tab(ix):
    Y = X[ix]; Ls = L[ix]; lr = lastr[ix]; out = {}
    def add(k, v): out[k] = out.get(k, 0) + v
    for k in range(1, K + 1):
        a, b = Y[:-k], Y[k:]; e = ((a == b) & (a != PAD)); n = e.sum(1); la, lb = Ls[:-k], Ls[k:]; d = np.abs(la - lb); mn = np.minimum(la, lb)
        add("equal lengths", n[d == 0].sum()); add("different lengths", n[d > 0].sum())
        for dd in (1, 2, 3): add(f"lengths differ by {dd}", n[d == dd].sum())
        add("lengths differ by 4+", n[d >= 4].sum())
        for m in (1, 2, 3, 4, 5): add(f"shorter word has {m}{'+' if m == 5 else ''} runes", n[(mn == m) if m < 5 else (mn >= 5)].sum())
        add("equal lengths, place 0", e[d == 0][:, 0].sum()); add("different lengths, place 0", e[d > 0][:, 0].sum())
        add("equal lengths, last place", (lr[:-k][d == 0] == lr[k:][d == 0]).sum())
        add("equal lengths 2", n[(d == 0) & (la == 2)].sum()); add("equal lengths 3", n[(d == 0) & (la == 3)].sum()); add("equal lengths 4", n[(d == 0) & (la == 4)].sum()); add("equal lengths 5+", n[(d == 0) & (la >= 5)].sum())
    return out


for b, nm in ((0, "even-sum words"), (1, "odd-sum words")):
    ix = np.flatnonzero(beta == b); Ls = L[ix]; groups = [np.flatnonzero(Ls == l) for l in np.unique(Ls)]
    real = tab(ix); nul = []
    for _ in range(500):
        p = np.arange(len(ix))
        for g in groups: p[g] = g[rng.permutation(len(g))]
        nul.append(tab(ix[p]))
    print(nm)
    for k in real:
        v = np.array([x[k] for x in nul]); print(f"   {k:32s} {int(real[k]):5d}   permuted {v.mean():7.1f} +- {v.std():5.1f}   excess {real[k] - v.mean():+7.1f}   z {(real[k] - v.mean()) / max(v.std(), 1e-9):+.2f}")
