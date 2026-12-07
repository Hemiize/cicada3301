"""Whole-word repeats between nearby even-sum words (k = 1..6, length >= 2): real words under a shared key
repeat function words exactly (THE, AND, OF ...); segments of a letter stream rarely do.  Real count vs the
permutation null, and the same for the W (words) and S (segments) controls of agm_word_or_segment2
(calibrated sharing f, 80 replicates each)."""
import sys, os; sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "agm_word_or_segment2.py"), encoding="utf-8").read()
exec(src.split("ev_real = build(")[0])
import lp
def rep(X):
    e = 0
    for g in range(1, K + 1):
        s = (Ls[:-g] == Ls[g:]) & (Ls[:-g] >= 2)
        e += int((X[:-g][s] == X[g:][s]).all(1).sum())
    return e
def rexcess(X, nperm=60):
    r = rep(X); nl = []
    for _ in range(nperm):
        Z = X.copy()
        for ix in groups: Z[ix] = X[rng.permutation(ix)]
        nl.append(rep(Z))
    return r, np.mean(nl), np.std(nl)
Xr = build([c[first[i]:first[i] + L[i]] for i in np.flatnonzero(beta == 0)])
r, m, s = rexcess(Xr, 2000); print(f"real: {r} repeated even words (k <= 6, len >= 2); null {m:.2f} ± {s:.2f}; excess {r - m:+.2f}")
for g in range(1, K + 1):
    sl = (Ls[:-g] == Ls[g:]) & (Ls[:-g] >= 2); ii = np.flatnonzero(sl & (Xr[:-g] == Xr[g:]).all(1))
    for i in ii: print("   g", g, "-".join(lp.LAT[v] for v in Xr[i] if v != PAD))
for kind, f in (("W", 0.167), ("S", 0.264)):
    ex = [ (lambda t: t[0] - t[1])(rexcess(build(encipher(plaintext(kind), f)), 30)) for _ in range(80)]
    print(f"{kind}: excess of repeated words {np.mean(ex):+.2f} ± {np.std(ex):.2f}; share of replicates with excess <= real {np.mean(np.array(ex) <= r - m):.3f}")
