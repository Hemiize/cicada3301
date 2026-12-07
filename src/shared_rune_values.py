import sys; sys.stdout.reconfigure(encoding="utf-8"); import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, lp, cumsum_key as CK
N = 29; rng = np.random.default_rng(81); M = 5; PAD = -1; K = 6
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); ws = np.add.reduceat(c, first); beta = ws % 2
X = np.full((nw, M), PAD)
for k in range(nw): X[k, :min(L[k], M)] = c[first[k]:first[k] + min(L[k], M)]
def tab(Y, Kmax=K):
    t = np.zeros((M, N))
    for k in range(1, Kmax + 1):
        a, b = Y[:-k], Y[k:]; e = (a == b) & (a != PAD)
        for p in range(M): t[p] += np.bincount(a[e[:, p], p], minlength=N)
    return t
for b, nm in ((0, "even"), (1, "odd")):
    ix = np.flatnonzero(beta == b); Y = X[ix]; Ls = L[ix]; groups = [np.flatnonzero(Ls == l) for l in np.unique(Ls)]
    real = tab(Y); nul = []
    for _ in range(400):
        p = np.arange(len(Y))
        for g in groups: p[g] = g[rng.permutation(len(g))]
        nul.append(tab(Y[p]))
    nul = np.array(nul)
    tot = real.sum(0); nt = nul.sum(1); z = (tot - nt.mean(0)) / nt.std(0)
    print(f"{nm}-sum words: shared rune value, all places: z per rune (F..EA)")
    print("   " + " ".join(f"{lp.LAT[i]}:{int(tot[i])}({z[i]:+.1f})" for i in range(N)))
    chi = (z ** 2).sum(); chin = (((nt - nt.mean(0)) / nt.std(0)) ** 2).sum(1)
    print(f"   sum of z squared {chi:.1f}; permuted {chin.mean():.1f} +- {chin.std():.1f}")
    ev_ = tot[0::2].sum(); od_ = tot[1::2].sum(); ne_ = nt[:, 0::2].sum(1); no_ = nt[:, 1::2].sum(1)
    print(f"   shared rune has an even index: {int(ev_)} (permuted {ne_.mean():.1f} +- {ne_.std():.1f}, z {(ev_ - ne_.mean()) / ne_.std():+.2f}); odd index: {int(od_)} (permuted {no_.mean():.1f} +- {no_.std():.1f}, z {(od_ - no_.mean()) / no_.std():+.2f})")
    for p in range(3):
        e2 = real[p, 0::2].sum(); o2 = real[p, 1::2].sum(); n2 = nul[:, p, 0::2].sum(1); m2 = nul[:, p, 1::2].sum(1)
        print(f"      place {p}: even-index rune {int(e2)} (z {(e2 - n2.mean()) / n2.std():+.2f}), odd-index rune {int(o2)} (z {(o2 - m2.mean()) / m2.std():+.2f})")
