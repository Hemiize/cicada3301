"""Other descriptions of the split.  For each two-class rule computed from the cipher word, the echo
(equal runes five apart inside words) in class 0 and class 1, and the same-place sharing between nearby
class-0 words (k = 1..6 class-0 words apart, null: class-0 words permuted among class-0 slots of the
same length, 200 times) and the same for class 1.  Rules: parity of S, (S mod 29) mod 2, (S mod 28) mod 2,
(prime sum mod 29) mod 2, bits 1..4 of the XOR of the 5-bit rune values, parity under relabellings
x -> a*x mod 29 (a = 2, 15, 3, 10...), parity of sum of (x+1), of the 1-based positions, Gray code parity,
popcount of the XOR sum, parity of the sum of squares mod 29, parity of the alternating sum mod 29."""
import sys, os; sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, lp, cumsum_key as CK
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
PR = np.array(lp.PRIME)
words = [c[first[i]:first[i] + L[i]] for i in range(nw)]
rng = np.random.default_rng(9)
def xs(x):
    r = 0
    for v in x: r ^= int(v)
    return r
R = {}
S = np.array([x.sum() for x in words])
R["S mod 2 (reference)"] = S % 2
R["(S mod 29) mod 2"] = (S % 29) % 2
R["(S mod 28) mod 2"] = (S % 28) % 2
R["(S mod 30) mod 2"] = (S % 30) % 2
R["(S mod 31) mod 2"] = (S % 31) % 2
P = np.array([PR[x].sum() for x in words])
R["(prime sum mod 29) mod 2"] = (P % 29) % 2
R["prime sum mod 4 >= 2"] = (P % 4) // 2
X = np.array([xs(x) for x in words])
for b in range(1, 5): R[f"bit {b} of XOR sum"] = (X >> b) & 1
R["popcount(XOR sum) mod 2"] = np.array([bin(v).count("1") % 2 for v in X])
for a in (2, 3, 4, 5, 10, 15, 14, 28):
    R[f"parity of sum of ({a}x mod 29)"] = np.array([((a * x) % 29).sum() % 2 for x in words])
R["parity of sum of (x mod 29)^2 mod 29"] = np.array([((x * x) % 29).sum() % 2 for x in words])
R["(alternating sum mod 29) mod 2"] = np.array([(x * (-1) ** np.arange(len(x))).sum() % 29 % 2 for x in words])
R["(sum of (j+1) x_j mod 29) mod 2"] = np.array([((np.arange(len(x)) + 1) * x).sum() % 29 % 2 for x in words])
R["S//2 mod 2"] = (S // 2) % 2
R["S mod 4 in {0,3}"] = np.isin(S % 4, (0, 3)).astype(int)
R["S mod 4 in {0,1}"] = np.isin(S % 4, (0, 1)).astype(int)
R["random split (control)"] = rng.integers(0, 2, nw)

M = 14; PAD = -1
Xm = np.full((nw, M), PAD)
for k in range(nw): Xm[k, :min(L[k], M)] = words[k][:M]
def echo(sel):
    e = n = 0
    for i in np.flatnonzero(sel):
        x = words[i]
        if len(x) > 5: e += int((x[5:] == x[:-5]).sum()); n += len(x) - 5
    return e, n
def share(Y):
    e = 0
    for g in range(1, 7):
        a, b = Y[:-g], Y[g:]; ok = (a != PAD) & (b != PAD); e += int(((a == b) & ok).sum())
    return e
def perm(Y, Ls):
    Z = Y.copy()
    for l in np.unique(Ls):
        ix = np.flatnonzero(Ls == l); Z[ix] = Y[rng.permutation(ix)]
    return Z
print(f"{'rule':42s} {'echo class0':>14s} {'echo class1':>14s} {'echo z':>7s} | share z class0, class1")
for nm, f in R.items():
    e0, n0 = echo(f == 0); e1, n1 = echo(f == 1); p = (e0 + e1) / (n0 + n1)
    z = (e0 / n0 - e1 / n1) / np.sqrt(p * (1 - p) * (1 / n0 + 1 / n1))
    zz = []
    for cls in (0, 1):
        Y = Xm[f == cls]; Ls = L[f == cls]; r = share(Y); nl = np.array([share(perm(Y, Ls)) for _ in range(200)])
        zz.append((r - nl.mean()) / nl.std())
    print(f"{nm:42s} {e0:3d}/{n0:4d} {100*e0/n0:4.1f}% {e1:3d}/{n1:4d} {100*e1/n1:4.1f}% {z:+7.2f} | {zz[0]:+.2f}  {zz[1]:+.2f}")
