"""Closer look at the one raised table of eqlen_key.py: odd-sum word against the nearest odd-sum
word of the same length (within W text words), runes at the same place, all places pooled.
(1) chi-square z with 1,000 permutations for W = 5, 8, 12, 20, 40, split by place 0, 1, 2, 3+;
diagonal and off-diagonal parts separately; (2) the same for even-even; (3) the most deviant
cells for W = 12."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
N = 29; PAD = -1; M = 10
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); ws = np.add.reduceat(c, first); beta = ws % 2
X = np.full((nw, M), PAD)
for q in range(nw): X[q, :min(L[q], M)] = c[first[q]:first[q] + min(L[q], M)]
rng = np.random.default_rng(21)
groups = {}
for q in range(nw): groups.setdefault((beta[q], L[q]), []).append(q)
groups = [np.array(g) for g in groups.values()]
SETS = {"all places": range(M), "place 0": [0], "place 1": [1], "place 2": [2], "places 3+": range(3, M)}


def pairs(cls, W):
    T_, K_ = [], []
    for n in range(nw):
        if beta[n] != cls: continue
        for m in range(n - 1, max(n - W, 0) - 1, -1):
            if beta[m] == cls and L[m] == L[n]: T_.append(n); K_.append(m); break
    return np.array(T_), np.array(K_)


def table(Xp, T_, K_, cols):
    Tb = np.zeros((N, N))
    for j in cols:
        a = Xp[K_, j]; b = Xp[T_, j]; m = (a != PAD) & (b != PAD); np.add.at(Tb, (a[m], b[m]), 1)
    return Tb


def chis(Tb):
    E = np.outer(Tb.sum(1), Tb.sum(0)) / max(Tb.sum(), 1); ok = E > 0; D = (Tb - E) ** 2 / np.where(ok, E, 1)
    eye = np.eye(N, dtype=bool)
    return D[ok].sum(), D[ok & ~eye].sum(), np.trace(Tb)


for cls, cname in ((1, "odd-odd"), (0, "even-even")):
    for W in (5, 8, 12, 20, 40):
        T_, K_ = pairs(cls, W)
        real = {k: chis(table(X, T_, K_, v)) for k, v in SETS.items()}; nul = {k: [] for k in SETS}
        for _ in range(1000 if W == 12 else 300):
            p = np.arange(nw)
            for g in groups: p[g] = g[rng.permutation(len(g))]
            Xp = X[p]
            for k, v in SETS.items(): nul[k].append(chis(table(Xp, T_, K_, v)))
        line = f"{cname}, nearest same-length word before within {W} ({len(T_)} pairs): "
        for k in SETS:
            a = np.array(nul[k]); r = real[k]
            line += f"  {k}: chi z {(r[0] - a[:, 0].mean()) / a[:, 0].std():+.2f} (P {(a[:, 0] >= r[0]).mean():.3f}), off-diagonal z {(r[1] - a[:, 1].mean()) / a[:, 1].std():+.2f}, diagonal {int(r[2])}/{a[:, 2].mean():.1f};"
        print(line)
T_, K_ = pairs(1, 12); Tb = table(X, T_, K_, range(M)); E = np.outer(Tb.sum(1), Tb.sum(0)) / Tb.sum()
Z = (Tb - E) / np.sqrt(E); idx = np.dstack(np.unravel_index(np.argsort(-np.abs(Z).ravel()), Z.shape))[0][:12]
print("odd-odd, W = 12, most deviant cells (earlier rune -> later rune: count / expected):")
print("   " + "   ".join(f"{lp.LAT[a]}->{lp.LAT[b]}: {int(Tb[a, b])}/{E[a, b]:.1f}" for a, b in idx))
