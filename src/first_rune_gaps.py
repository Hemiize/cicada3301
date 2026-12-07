import sys
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, lp, cumsum_key as CK
rng = np.random.default_rng(1)
Ly = CK.layout(); c = Ly["c"].astype(int); n = len(c); w = Ly["w"]; sec = Ly["sec"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; ws = np.add.reduceat(c, first); beta = ws % 2
NW = len(L); f0 = c[first]
def row(A, B, eq=True, G=30):
    out = []
    for g in range(1, G + 1):
        a = np.arange(NW - g); b = a + g
        m = (beta[a] == A) & (beta[b] == B) & ((L[a] == L[b]) if eq else (L[a] != L[b])) & (L[a] >= 2) & (L[b] >= 2)
        out.append((int((f0[a[m]] == f0[b[m]]).sum()), m.sum() / 29))
    return out
for nm, A, B, eq in (("odd-odd equal length", 1, 1, True), ("even-even equal length", 0, 0, True), ("mixed equal length", 1, 0, True), ("mixed equal length (e,o)", 0, 1, True), ("odd-odd other length", 1, 1, False), ("even-even other length", 0, 0, False)):
    r = row(A, B, eq)
    print(nm)
    print("   gap  :", " ".join(f"{g:3d}" for g in range(1, 31)))
    print("   equal:", " ".join(f"{x[0]:3d}" for x in r))
    print("   exp  :", " ".join(f"{x[1]:3.0f}" for x in r))
    tot = [(sum(x[0] for x in r[a:b]), sum(x[1] for x in r[a:b])) for a, b in ((0, 5), (5, 7), (7, 12), (12, 20), (20, 30))]
    print("   gaps 1-5, 6-7, 8-12, 13-20, 21-30:", " | ".join(f"{o} vs {e:.1f} (z {(o-e)/np.sqrt(e):+.1f})" for o, e in tot))
# counted in same-class same-length words instead of text words: k-th next odd-sum word of the same length
print("odd-sum words of one length in text order: equal first runes with the k-th next such word")
for par in (1, 0):
    res = np.zeros((2, 13))
    for l in range(2, 13):
        idx = np.where((L == l) & (beta == par))[0]
        for k in range(1, 13):
            if len(idx) > k:
                a, b = idx[:-k], idx[k:]
                near = (b - a) <= 40
                res[0, k] += (f0[a[near]] == f0[b[near]]).sum(); res[1, k] += near.sum() / 29
    print("  parity", par, " k=1..12:", " ".join(f"{int(res[0,k])}/{res[1,k]:.1f}" for k in range(1, 13)))
