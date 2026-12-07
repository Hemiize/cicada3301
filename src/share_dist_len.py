"""Sharing between even-sum words by distance AND signed length difference.  A key element chosen
by (running number + length) or (running number - length) would let two words share exactly when
their length difference equals their distance.  Table: rows = distance (in text words 1..10, and
in even-sum words 1..8), columns = length of the second word minus length of the first, -6..+6.
Entries: z of the same-place agreements (places 0-4) against even-sum words permuted among
even-sum slots of the same length; below each table the excess in agreements."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
N = 29; rng = np.random.default_rng(131); M = 5; PAD = -1
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); ws = np.add.reduceat(c, first); beta = ws % 2
X = np.full((nw, M), PAD)
for k in range(nw): X[k, :min(L[k], M)] = c[first[k]:first[k] + min(L[k], M)]
ev = np.flatnonzero(beta == 0); ne = len(ev); Ls = L[ev]; groups = [np.flatnonzero(Ls == l) for l in np.unique(Ls)]
DM = 10; KM = 8; R = 6


def tab(Y):
    T = np.zeros((DM + 1, 2 * R + 1)); Tk = np.zeros((KM + 1, 2 * R + 1))
    for k in range(1, 14):
        a, b = Y[:-k], Y[k:]; n = ((a == b) & (a != PAD)).sum(1).astype(float); d = ev[k:] - ev[:-k]; dl = np.clip(Ls[k:] - Ls[:-k], -R, R) + R
        m = d <= DM; np.add.at(T, (d[m], dl[m]), n[m])
        if k <= KM: np.add.at(Tk, (np.full(len(n), k), dl), n)
    return T, Tk


real = tab(X[ev]); nul = []
for _ in range(600):
    p = np.arange(ne)
    for g in groups: p[g] = g[rng.permutation(len(g))]
    nul.append(tab(X[ev][p]))
for i, (nm, rows) in enumerate((("distance in text words", range(1, DM + 1)), ("distance in even-sum words", range(1, KM + 1)))):
    Rl = real[i]; Nn = np.array([n[i] for n in nul]); z = (Rl - Nn.mean(0)) / np.maximum(Nn.std(0), 1e-9); ex = Rl - Nn.mean(0)
    print(f"{nm}: z by length difference (second minus first)")
    print("        " + " ".join(f"{d:+5d}" for d in range(-R, R + 1)))
    for r in rows: print(f"   {r:3d}  " + " ".join(f"{v:+5.1f}" for v in z[r]))
    print("   excess of agreements")
    for r in rows: print(f"   {r:3d}  " + " ".join(f"{v:+5.0f}" for v in ex[r]))
    # ridges
    for name, f in (("difference = +distance", lambda r: r), ("difference = -distance", lambda r: -r), ("difference = 0", lambda r: 0)):
        cells = [(r, f(r) + R) for r in rows if abs(f(r)) <= R]
        v = sum(Rl[a, b] for a, b in cells); nn = np.array([sum(n[a, b] for a, b in cells) for n in Nn])
        print(f"   ridge {name}: {v:.0f} against {nn.mean():.1f} +- {nn.std():.1f} (z {(v - nn.mean()) / nn.std():+.2f})")
    zn = (Nn - Nn.mean(0)) / np.maximum(Nn.std(0), 1e-9)
    sel = [r for r in rows]
    print(f"   largest |z| in the table {np.abs(z[sel]).max():.2f}; permuted tables {np.mean([np.abs(x[sel]).max() for x in zn]):.2f} +- {np.std([np.abs(x[sel]).max() for x in zn]):.2f}")
