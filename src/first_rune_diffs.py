import sys
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, lp, cumsum_key as CK
rng = np.random.default_rng(1)
Ly = CK.layout(); c = Ly["c"].astype(int); n = len(c); w = Ly["w"]; sec = Ly["sec"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; ws = np.add.reduceat(c, first); beta = ws % 2
NW = len(L); f0 = c[first]; last = c[first + L - 1]
def table(bA, bB, G=5, place="first", eq_len=True, f=None, Lx=None, bx=None):
    f = f0 if f is None else f; Lx = L if Lx is None else Lx; bx = beta if bx is None else bx
    d = np.zeros(29, int)
    for g in range(1, G + 1):
        a = np.arange(NW - g); b = a + g
        m = (bx[a] == bA) & (bx[b] == bB) & ((Lx[a] == Lx[b]) if eq_len else (Lx[a] != Lx[b])) & (Lx[a] >= 2)
        d += np.bincount((f[b[m]] - f[a[m]]) % 29, minlength=29)
    return d
def chi(d, skip0=True):
    x = d[1:] if skip0 else d
    e = x.sum() / len(x); return ((x - e) ** 2 / e).sum()
for nm, (A, B) in (("odd-odd", (1, 1)), ("even-even", (0, 0)), ("odd-even", (1, 0)), ("even-odd", (0, 1))):
    d = table(A, B)
    # null: words permuted among slots of the same length and parity
    nl = []
    for _ in range(300):
        f = f0.copy()
        key = L * 2 + beta
        for k in np.unique(key):
            idx = np.where(key == k)[0]; f[idx] = f0[rng.permutation(idx)]
        nl.append(chi(table(A, B, f=f)))
    nl = np.array(nl)
    print(f"{nm}: pairs {d.sum()}, equal {d[0]}; differences 1..28: {d[1:].tolist()}")
    print(f"    chi-square of the non-zero differences {chi(d):.1f} (df 27); permuted {nl.mean():.1f} +- {nl.std():.1f}; share >= {(nl >= chi(d)).mean():.3f}")
# odd-odd by gap
for g in range(1, 9):
    a = np.arange(NW - g); b = a + g
    m = (beta[a] == 1) & (beta[b] == 1) & (L[a] == L[b]) & (L[a] >= 2)
    print(f"  odd-odd gap {g}: pairs {m.sum()}, equal first {(f0[a[m]] == f0[b[m]]).sum()}, expected {m.sum()/29:.1f}")
# sum of the two first runes instead of difference
for nm, (A, B) in (("odd-odd", (1, 1)), ("even-even", (0, 0))):
    s = np.zeros(29, int)
    for g in range(1, 6):
        a = np.arange(NW - g); b = a + g
        m = (beta[a] == A) & (beta[b] == B) & (L[a] == L[b]) & (L[a] >= 2)
        s += np.bincount((f0[b[m]] + f0[a[m]]) % 29, minlength=29)
    e = s.sum() / 29
    print(f"{nm}: sums of the two first runes chi-square {((s - e) ** 2 / e).sum():.1f} (df 28)")
