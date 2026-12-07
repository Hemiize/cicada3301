"""Sharing between even-sum words by distance and place.  Rows: distance in text words d = 1..20
(left) and distance in even-sum words k = 1..12 (right); columns: place 0, 1, 2, 3-4, all.
Entries: agreements / pairs and z against even-sum words permuted among even-sum slots of the
same length.  Also: by the number of odd-sum words standing between the two, and whether the
two words stand in the same printed line."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
N = 29; rng = np.random.default_rng(91); M = 5; PAD = -1
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]; sec = Ly["sec"]; ln = Ly["ln"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); ws = np.add.reduceat(c, first); beta = ws % 2
X = np.full((nw, M), PAD)
for k in range(nw): X[k, :min(L[k], M)] = c[first[k]:first[k] + min(L[k], M)]
ev = np.flatnonzero(beta == 0); ne = len(ev); Ls = L[ev]; groups = [np.flatnonzero(Ls == l) for l in np.unique(Ls)]
lnid = sec[first] * 10000 + ln[first]
COLS = [("place 0", [0]), ("place 1", [1]), ("place 2", [2]), ("places 3-4", [3, 4]), ("all", [0, 1, 2, 3, 4])]
DMAX = 20; KMAX = 12


def tables(Y):
    """Y: ne x M matrix in slot order.  Returns dict of count arrays."""
    T = np.zeros((DMAX + 1, M)); Tk = np.zeros((KMAX + 1, M)); To = np.zeros((8, M)); Tl = np.zeros((2, M))
    for k in range(1, 26):
        a, b = Y[:-k], Y[k:]; e = ((a == b) & (a != PAD)).astype(float); d = ev[k:] - ev[:-k]
        if k <= KMAX: Tk[k] = e.sum(0)
        m = d <= DMAX
        np.add.at(T, d[m], e[m])
        if k <= 6:
            nodd = np.minimum(d - k, 7); np.add.at(To, nodd, e)
            same = (lnid[ev[k:]] == lnid[ev[:-k]]).astype(int); np.add.at(Tl, same, e)
    return T, Tk, To, Tl


def npairs():
    Y = X[ev]; T = np.zeros((DMAX + 1, M)); Tk = np.zeros((KMAX + 1, M)); To = np.zeros((8, M)); Tl = np.zeros((2, M))
    for k in range(1, 26):
        a, b = Y[:-k], Y[k:]; e = ((a != PAD) & (b != PAD)).astype(float); d = ev[k:] - ev[:-k]
        if k <= KMAX: Tk[k] = e.sum(0)
        m = d <= DMAX; np.add.at(T, d[m], e[m])
        if k <= 6:
            np.add.at(To, np.minimum(d - k, 7), e); np.add.at(Tl, (lnid[ev[k:]] == lnid[ev[:-k]]).astype(int), e)
    return T, Tk, To, Tl


real = tables(X[ev]); NP = npairs(); nul = []
for _ in range(500):
    p = np.arange(ne)
    for g in groups: p[g] = g[rng.permutation(len(g))]
    nul.append(tables(X[ev][p]))


def show(i, rows, label):
    R = real[i]; Nn = np.array([n[i] for n in nul]); P_ = NP[i]
    print(label)
    for r, nm in rows:
        line = f"   {nm:26s}"
        for cn, cols in COLS:
            v = R[r, cols].sum(); nn = Nn[:, r][:, cols].sum(1); pp = P_[r, cols].sum()
            line += f"  {cn} {int(v):4d}/{int(pp):5d} ({100 * v / max(pp, 1):4.1f} %, z {(v - nn.mean()) / max(nn.std(), 1e-9):+.1f})"
        print(line)


show(0, [(d, f"{d} text words apart") for d in range(1, DMAX + 1)], "even-sum word pairs by distance in the text")
show(1, [(k, f"{k} even-sum words apart") for k in range(1, KMAX + 1)], "by distance counted in even-sum words")
show(2, [(o, f"{o}{'+' if o == 7 else ''} odd-sum words between") for o in range(8)], "pairs up to six even-sum words apart, by the number of odd-sum words between them")
show(3, [(0, "different printed lines"), (1, "same printed line")], "pairs up to six even-sum words apart, by line")
