"""Do the same-place coincidences between nearby even-sum words cluster in pairs (whole sets of alphabets
shared by two words) or are they spread one per pair?  Count pairs (k = 1..6) with >= 2 and >= 3 same-place
equal runes, real vs permutation null, and the excess for the W and S controls (calibrated f)."""
import sys, os; sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "agm_word_or_segment2.py"), encoding="utf-8").read()
exec(src.split("ev_real = build(")[0])
def cl(X):
    out = np.zeros(3)
    for g in range(1, K + 1):
        m = ((X[:-g] == X[g:]) & (X[:-g] != PAD)).sum(1); out += [(m >= 1).sum(), (m >= 2).sum(), (m >= 3).sum()]
    return out
def ex(X, nperm=60):
    r = cl(X); acc = []
    for _ in range(nperm):
        Z = X.copy()
        for ix in groups: Z[ix] = X[rng.permutation(ix)]
        acc.append(cl(Z))
    acc = np.array(acc); return r, acc.mean(0), acc.std(0)
Xr = build([c[first[i]:first[i] + L[i]] for i in np.flatnonzero(beta == 0)])
r, m, s = ex(Xr, 2000)
print("real: pairs with >=1 / >=2 / >=3 equal places: " + "  ".join(f"{int(r[k])} (null {m[k]:.1f} ± {s[k]:.1f}, z {(r[k]-m[k])/s[k]:+.2f})" for k in range(3)))
for kind, f in (("W", 0.167), ("S", 0.264)):
    E = np.array([(lambda t: t[0] - t[1])(ex(build(encipher(plaintext(kind), f)), 30)) for _ in range(60)])
    print(f"{kind}: excess >=1 {E[:,0].mean():+.1f} ± {E[:,0].std():.1f}, >=2 {E[:,1].mean():+.1f} ± {E[:,1].std():.1f}, >=3 {E[:,2].mean():+.1f} ± {E[:,2].std():.1f}; share of replicates with >=2 excess <= real {np.mean(E[:,1] <= r[1]-m[1]):.3f}")
