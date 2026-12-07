"""Agreement at the same place between two words up to five apart, by the ORDERED parity of the
pair (earlier word / later word: EE, oE, Eo, oo), equal and different length, places 0-3 and
last; permutation null (same parity and length slots; 1,000 permutations).  Also by distance
1..8 for place 0."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
N = 29; PAD = -1; M = 4; K = 5
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); ws = np.add.reduceat(c, first); beta = ws % 2
X = np.full((nw, M + 1), PAD)
for q in range(nw):
    X[q, :min(L[q], M)] = c[first[q]:first[q] + min(L[q], M)]; X[q, M] = c[first[q] + L[q] - 1]
rng = np.random.default_rng(5)
groups = {}
for q in range(nw): groups.setdefault((beta[q], L[q]), []).append(q)
groups = [np.array(g) for g in groups.values()]
NAMES = ("EE", "oE", "Eo", "oo")


def stat(Xp, dmin=1, dmax=K):
    out = np.zeros((2, M + 1, 4)); tot = np.zeros((2, M + 1, 4))
    for d in range(dmin, dmax + 1):
        a = np.arange(nw - d); b = a + d; pc = beta[a] + 2 * beta[b]   # 0 EE, 1 oE, 2 Eo, 3 oo
        eqlen = L[a] == L[b]
        for col in range(M + 1):
            m = (Xp[a, col] != PAD) & (Xp[b, col] != PAD); e = m & (Xp[a, col] == Xp[b, col])
            for rel, mm in ((0, eqlen), (1, ~eqlen)):
                out[rel, col] += np.bincount(pc[e & mm], minlength=4); tot[rel, col] += np.bincount(pc[m & mm], minlength=4)
    return out, tot


def perm():
    p = np.arange(nw)
    for g in groups: p[g] = g[rng.permutation(len(g))]
    return X[p]


real, tot = stat(X)
nul = np.array([stat(perm())[0] for _ in range(1000)]); mu = nul.mean(0); sd = nul.std(0)
for rel, rname in ((0, "EQUAL length"), (1, "DIFFERENT length")):
    print(f"pairs up to {K} words apart, {rname} (earlier/later parity): agreements, permutation mean, z")
    for col in range(M + 1):
        print(f"   {'place ' + str(col) if col < M else 'last   '}: " + "   ".join(f"{NAMES[k]} {int(real[rel, col, k]):3d} / {mu[rel, col, k]:5.1f} (z {(real[rel, col, k] - mu[rel, col, k]) / sd[rel, col, k]:+.1f})" for k in range(4)))
print("places 0-2 together, any length:")
r = real[:, :3].sum((0, 1)); m_ = nul[:, :, :3].sum((1, 2))
print("   " + "   ".join(f"{NAMES[k]} {int(r[k])} / {m_[:, k].mean():.1f} (z {(r[k] - m_[:, k].mean()) / m_[:, k].std():+.1f})" for k in range(4)))
print("place 0, any length, by distance (z per ordered class):")
for d in range(1, 9):
    rr, tt = stat(X, d, d); nn = np.array([stat(perm(), d, d)[0] for _ in range(300)])
    v = rr[:, 0].sum(0); n0 = nn[:, :, 0].sum(1)
    print(f"   {d}: " + "   ".join(f"{NAMES[k]} {int(v[k]):3d} / {n0[:, k].mean():5.1f} (z {(v[k] - n0[:, k].mean()) / n0[:, k].std():+.1f})" for k in range(4)))
