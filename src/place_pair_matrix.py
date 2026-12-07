"""Equal runes at places a < b of the same word, for every pair of places, separately for words
with an even and an odd index sum.  A key that is reused inside a word in any fixed pattern
(cycle, back-and-forth, mirror) shows as cells above chance (3.45 %)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); ws = np.add.reduceat(c, first)
M = 12
def mat(sel, from_end=False):
    E = np.zeros((M, M)); Nn = np.zeros((M, M))
    for k in np.flatnonzero(sel):
        x = c[first[k]:first[k] + L[k]]
        if from_end: x = x[::-1]
        m = min(len(x), M)
        eqm = x[:m, None] == x[None, :m]
        E[:m, :m] += eqm; Nn[:m, :m] += 1
    return E, Nn
for nm, sel in (("even index sum", ws % 2 == 0), ("odd index sum", ws % 2 == 1)):
    for fe in (False, True):
        E, Nn = mat(sel, fe)
        print(f"\nwords with an {nm}, places counted from the {'END' if fe else 'start'}: equal/pairs per cell (a = row, b = column), cells with 40+ pairs; * = z above 2.5")
        for a in range(M - 1):
            line = f"  a={a:2d}: "
            for b in range(a + 1, M):
                if Nn[a, b] < 40: line += "      -     "; continue
                p = 0.0345 if b - a > 1 else 0.0066
                z = (E[a, b] - Nn[a, b] * p) / (Nn[a, b] * p * (1 - p)) ** .5
                line += f"{int(E[a, b]):3d}/{int(Nn[a, b]):4d}{'*' if z > 2.5 else ' '}  "
            print(line)
