"""Where does the local sharing between even-sum words sit?
A. pairs inside one sentence (clause) / line against pairs across a boundary
B. finer classes of the word (index sum mod m, parity of first / last rune, number of odd runes
   mod 4, ...): same-place coincidences between nearby words of the same class (k = 1..6 counted
   in words of that class); null: words permuted among slots of the same length and class.
C. place a of the earlier word against place b of the later one (even-sum words, k = 1..6)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]; sec = Ly["sec"]; cl = Ly["cl"]; ln = Ly["ln"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; last = first + L - 1; nw = len(L); ws = np.add.reduceat(c, first); beta = ws % 2
wsec = sec[first]; wcl = wsec * 10000 + cl[first]; wln = wsec * 10000 + ln[first]
M = 14; PAD = -1
X = np.full((nw, M), PAD)
for k in range(nw): X[k, :min(L[k], M)] = c[first[k]:first[k] + min(L[k], M)]
rng = np.random.default_rng(4); K = 6
def perm_groups(Y, G):
    Z = Y.copy()
    for g in np.unique(G):
        ix = np.flatnonzero(G == g)
        if len(ix) > 1: Z[ix] = Y[rng.permutation(ix)]
    return Z
def stat(Y, K=K, same=None, lab=None):
    e = 0; n = 0
    for g in range(1, K + 1):
        a, b = Y[:-g], Y[g:]; ok = (a != PAD) & (b != PAD)
        if lab is not None: ok &= ((lab[:-g] == lab[g:]) == same)[:, None]
        e += int(((a == b) & ok).sum()); n += int(ok.sum())
    return e, n
ev = beta == 0; Y = X[ev]; Ls = L[ev]
print("A. even-sum words, k = 1..6: pairs inside one unit against pairs across a boundary (null: words permuted among even-sum slots of the same length, 1,000 times)")
for nm, lab in (("sentence", wcl[ev]), ("line", wln[ev]), ("section", wsec[ev])):
    for same in (True, False):
        e, n = stat(Y, same=same, lab=lab); null = np.array([stat(perm_groups(Y, Ls), same=same, lab=lab)[0] for _ in range(1000)])
        print(f"   {'same' if same else 'different'} {nm}: {e} of {n} ({100 * e / n:.2f} %); permuted {null.mean():.1f} ± {null.std():.1f}; z {(e - null.mean()) / null.std():+.2f}")
sys.stdout.flush()
print("B. finer classes: same-place coincidences between words of one class, k = 1..6 counted inside the class (null: permuted among slots of the same length and class, 400 times)")
nodd = np.add.reduceat(c % 2, first)
cls = {"sum mod 2": ws % 2, "sum mod 3": ws % 3, "sum mod 4": ws % 4, "sum mod 5": ws % 5, "sum mod 6": ws % 6, "sum mod 8": ws % 8, "sum mod 29": ws % 29,
       "first rune parity": c[first] % 2, "last rune parity": c[last] % 2, "sum parity x last rune parity": (ws % 2) * 2 + c[last] % 2, "sum parity x first rune parity": (ws % 2) * 2 + c[first] % 2,
       "length parity": L % 2, "sum parity x length parity": (ws % 2) * 2 + L % 2, "odd runes mod 4": nodd % 4, "prime sum parity": np.add.reduceat(np.array(lp.PRIME)[c], first) % 2,
       "sum + length mod 2 (F = 1)": (ws + L) % 2, "sum of squares mod 2": np.add.reduceat(c * c, first) % 2, "sum // 2 mod 2": (ws // 2) % 2,
       "even sum, first rune mod 3": np.where(ev, c[first] % 3, -1), "even sum, length mod 5": np.where(ev, L % 5, -1), "even sum, word number mod 2": np.where(ev, np.cumsum(ev) % 2, -1), "even sum, word number mod 3": np.where(ev, np.cumsum(ev) % 3, -1), "even sum, word number mod 5": np.where(ev, np.cumsum(ev) % 5, -1)}
for nm, C in cls.items():
    line = f"   {nm}:"
    for v in np.unique(C):
        if v < 0: continue
        s = C == v
        if s.sum() < 80: continue
        Yv = X[s]; G = L[s]; e, n = stat(Yv); null = np.array([stat(perm_groups(Yv, G))[0] for _ in range(400)])
        line += f"  [{v}] {e}/{n} = {100 * e / n:.2f} % z {(e - null.mean()) / max(null.std(), 1e-9):+.1f}"
    print(line); sys.stdout.flush()
print("C. even-sum words, k = 1..6: place a of the earlier word (rows) against place b of the later word (columns); z against the permutation null (300 times)")
def mat(Y):
    Mx = np.zeros((6, 6)); Nx = np.zeros((6, 6))
    for g in range(1, K + 1):
        A, B = Y[:-g, :6], Y[g:, :6]
        for a in range(6):
            for b in range(6):
                ok = (A[:, a] != PAD) & (B[:, b] != PAD); Mx[a, b] += ((A[:, a] == B[:, b]) & ok).sum(); Nx[a, b] += ok.sum()
    return Mx, Nx
Mx, Nx = mat(Y); nulls = np.array([mat(perm_groups(Y, Ls))[0] for _ in range(300)]); Z = (Mx - nulls.mean(0)) / nulls.std(0)
for a in range(6): print("   " + "  ".join(f"{100 * Mx[a, b] / Nx[a, b]:5.2f} ({Z[a, b]:+.1f})" for b in range(6)))
diag = np.trace(Mx); off = Mx.sum() - diag; dn = np.array([np.trace(m) for m in nulls]); on = nulls.sum((1, 2)) - dn
print(f"   same place: {int(diag)} against {dn.mean():.1f} ± {dn.std():.1f} (z {(diag - dn.mean()) / dn.std():+.2f}); different place: {int(off)} against {on.mean():.1f} ± {on.std():.1f} (z {(off - on.mean()) / on.std():+.2f})")
# counted from the end of the word
Xe = np.full((nw, M), PAD)
for k in range(nw): Xe[k, :min(L[k], M)] = c[first[k]:first[k] + L[k]][::-1][:M]
Ye = Xe[ev]; e, n = stat(Ye); null = np.array([stat(perm_groups(Ye, Ls))[0] for _ in range(1000)])
print(f"   places counted from the end of the word: {e} of {n}; permuted {null.mean():.1f} ± {null.std():.1f}; z {(e - null.mean()) / null.std():+.2f}")
