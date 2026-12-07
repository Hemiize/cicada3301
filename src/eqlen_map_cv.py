"""Held-out test of a fixed rune-to-rune map between an odd-sum word and the nearest odd-sum word
of the same length before it (same place, all places pooled).  The table of eqlen_key2.py was
raised (z +3.3 to +3.7) and its heaviest cells fall in different rows and columns.
(1) Fit: the best permutation g (assignment problem) on the pairs of one half of the text;
score: weight of the cells (x, g(x)) in the other half, against (a) its expectation from the
margins and (b) the same fit-and-score on permuted texts (words permuted among slots of the
same parity and length; 400 permutations).  Halves: first / second by word number, and
odd / even numbered sections.  W = 5, 8, 12, 20; odd-odd and even-even.
(2) Whole text: weight of the best permutation against the permuted texts (the overfit is the
same in both).
(3) The same with the map allowed to depend on the distance in class rank (1 only)."""
import sys, os
import numpy as np
from scipy.optimize import linear_sum_assignment
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
N = 29; PAD = -1; M = 10
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]; sec = Ly["sec"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); ws = np.add.reduceat(c, first); beta = ws % 2
wsec = sec[first]
X = np.full((nw, M), PAD)
for q in range(nw): X[q, :min(L[q], M)] = c[first[q]:first[q] + min(L[q], M)]
rng = np.random.default_rng(31)
groups = {}
for q in range(nw): groups.setdefault((beta[q], L[q]), []).append(q)
groups = [np.array(g) for g in groups.values()]
SPLITS = {"first half / second half": np.arange(nw) < nw // 2, "sections 7, 9, 12, 14 / the others": np.isin(wsec, (7, 9, 12, 14))}


def pairs(cls, W):
    T_, K_ = [], []
    for n in range(nw):
        if beta[n] != cls: continue
        for m in range(n - 1, max(n - W, 0) - 1, -1):
            if beta[m] == cls and L[m] == L[n]: T_.append(n); K_.append(m); break
    return np.array(T_), np.array(K_)


def table(Xp, T_, K_):
    Tb = np.zeros((N, N))
    for j in range(M):
        a = Xp[K_, j]; b = Xp[T_, j]; m = (a != PAD) & (b != PAD); np.add.at(Tb, (a[m], b[m]), 1)
    return Tb


def best(Tb):
    t = Tb.copy(); np.fill_diagonal(t, -1e6); r, cc = linear_sum_assignment(-t); return cc, t[r, cc].sum()


def cv(Xp, T_, K_, half):
    out = []
    for flip in (False, True):
        tr = half[T_] ^ flip; A = table(Xp, T_[tr], K_[tr]); B = table(Xp, T_[~tr], K_[~tr])
        g, _ = best(A); E = np.outer(B.sum(1), B.sum(0)) / max(B.sum(), 1)
        out.append(B[np.arange(N), g].sum() - E[np.arange(N), g].sum())
    return sum(out)


for cls, cname in ((1, "odd-odd"), (0, "even-even")):
    for W in (5, 8, 12, 20):
        T_, K_ = pairs(cls, W)
        real_w = best(table(X, T_, K_))[1]; real_cv = {k: cv(X, T_, K_, h) for k, h in SPLITS.items()}
        nw_, ncv = [], {k: [] for k in SPLITS}
        for _ in range(400):
            p = np.arange(nw)
            for g in groups: p[g] = g[rng.permutation(len(g))]
            Xp = X[p]; nw_.append(best(table(Xp, T_, K_))[1])
            for k, h in SPLITS.items(): ncv[k].append(cv(Xp, T_, K_, h))
        nw_ = np.array(nw_)
        line = f"{cname}, W = {W} ({len(T_)} pairs): best map on the whole text {real_w:.0f} against {nw_.mean():.1f} +- {nw_.std():.1f} (z {(real_w - nw_.mean()) / nw_.std():+.2f}, P {(nw_ >= real_w).mean():.3f})"
        for k in SPLITS:
            a = np.array(ncv[k]); line += f";  held-out excess, {k}: {real_cv[k]:+.1f} against {a.mean():+.1f} +- {a.std():.1f} (z {(real_cv[k] - a.mean()) / a.std():+.2f})"
        print(line); sys.stdout.flush()
T_, K_ = pairs(1, 12); g, wt = best(table(X, T_, K_)); Tb = table(X, T_, K_); E = np.outer(Tb.sum(1), Tb.sum(0)) / Tb.sum()
print("best map on the whole text, odd-odd W = 12 (earlier -> later: count / expected):")
print("   " + "  ".join(f"{lp.LAT[x]}->{lp.LAT[g[x]]} {int(Tb[x, g[x]])}/{E[x, g[x]]:.1f}" for x in range(N)))
