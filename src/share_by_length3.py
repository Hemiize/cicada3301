import sys; sys.stdout.reconfigure(encoding="utf-8"); import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, lp, cumsum_key as CK
N = 29; rng = np.random.default_rng(121); M = 5; PAD = -1; K = 6
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); ws = np.add.reduceat(c, first); beta = ws % 2
X = np.full((nw, M), PAD)
for k in range(nw): X[k, :min(L[k], M)] = c[first[k]:first[k] + min(L[k], M)]
def tab(ix):
    Y = X[ix]; Ls = L[ix]; out = {}
    def add(k, v): out[k] = out.get(k, 0) + v
    for k in range(1, K + 1):
        a, b = Y[:-k], Y[k:]; e = ((a == b) & (a != PAD)); n = e.sum(1); la, lb = Ls[:-k], Ls[k:]; d = lb - la
        for dd in range(-4, 5): add(f"second minus first length = {dd:+d}", n[d == dd].sum())
        add("difference odd", n[d % 2 == 1].sum()); add("difference even, not 0", n[(d % 2 == 0) & (d != 0)].sum()); add("difference 0", n[d == 0].sum())
        add("both lengths odd, different", n[(la % 2 == 1) & (lb % 2 == 1) & (d != 0)].sum()); add("both lengths even, different", n[(la % 2 == 0) & (lb % 2 == 0) & (d != 0)].sum())
        for l1 in range(1, 7):
            for l2 in range(l1, 7):
                m = ((la == l1) & (lb == l2)) | ((la == l2) & (lb == l1)); add(f"lengths {l1},{l2}", n[m].sum())
    return out
ix = np.flatnonzero(beta == 0); Ls = L[ix]; groups = [np.flatnonzero(Ls == l) for l in np.unique(Ls)]
real = tab(ix); nul = []
for _ in range(500):
    p = np.arange(len(ix))
    for g in groups: p[g] = g[rng.permutation(len(g))]
    nul.append(tab(ix[p]))
for k in real:
    v = np.array([x[k] for x in nul])
    if k.startswith("lengths"):
        continue
    print(f"   {k:36s} {int(real[k]):5d}   permuted {v.mean():7.1f} +- {v.std():5.1f}   excess {real[k] - v.mean():+7.1f} ({100 * (real[k] / v.mean() - 1):+5.1f} %)   z {(real[k] - v.mean()) / max(v.std(), 1e-9):+.2f}")
print("matrix of excess in percent (z) by the two lengths:")
for l1 in range(1, 7):
    row = []
    for l2 in range(1, 7):
        k = f"lengths {min(l1, l2)},{max(l1, l2)}"; v = np.array([x[k] for x in nul]); row.append(f"{100 * (real[k] / v.mean() - 1):+4.0f}%({(real[k] - v.mean()) / v.std():+.1f})")
    print(f"   {l1}: " + "  ".join(row))
