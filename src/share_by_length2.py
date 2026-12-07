"""Follow-up to share_by_length.py: same-place agreements between nearby words of EQUAL length
and of DIFFERENT length, for even-even, odd-odd and even-odd pairs, by distance in text words
(1..12), with absolute rates.  Null 1: words permuted among slots of the same parity and length
(z).  Null 2: the flat rate 1/29 (shown as 'flat').  Also the global rate: all pairs of words of
equal length anywhere in the text (is the baseline itself raised?)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
N = 29; rng = np.random.default_rng(111); M = 5; PAD = -1; D = 12
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); ws = np.add.reduceat(c, first); beta = ws % 2
X0 = np.full((nw, M), PAD)
for k in range(nw): X0[k, :min(L[k], M)] = c[first[k]:first[k] + min(L[k], M)]
KIND = {"even-even": (0, 0), "odd-odd": (1, 1), "even-odd": (0, 1)}


def tab(X):
    out = np.zeros((3, 2, D + 1, 2))        # kind, equal/different, distance, (agreements, pairs)
    for d in range(1, D + 1):
        a, b = X[:-d], X[d:]; ok = (a != PAD) & (b != PAD); e = (a == b) & ok
        eqlen = L[:-d] == L[d:]; ba, bb = beta[:-d], beta[d:]
        for i, (nm, (p, q)) in enumerate(KIND.items()):
            m = ((ba == p) & (bb == q)) | ((ba == q) & (bb == p))
            for j, sel in enumerate((m & eqlen, m & ~eqlen)):
                out[i, j, d, 0] = e[sel].sum(); out[i, j, d, 1] = ok[sel].sum()
    return out


real = tab(X0); nul = []
key = beta * 100 + L; groups = [np.flatnonzero(key == k) for k in np.unique(key)]
for _ in range(400):
    p = np.arange(nw)
    for g in groups: p[g] = g[rng.permutation(len(g))]
    nul.append(tab(X0[p])[..., 0])
nul = np.array(nul)
for i, nm in enumerate(KIND):
    for j, ln in enumerate(("equal length", "different length")):
        print(f"{nm}, {ln}: agreements / place pairs (rate; flat expectation; z against permuted)")
        for d in range(1, D + 1):
            a, n = real[i, j, d]; v = nul[:, i, j, d]
            print(f"   {d:2d} text words apart: {int(a):4d} / {int(n):5d}  ({100 * a / max(n, 1):4.1f} %; flat {n / N:6.1f}; permuted {v.mean():6.1f} +- {v.std():4.1f}; z {(a - v.mean()) / max(v.std(), 1e-9):+.2f})")
        for lo, hi in ((1, 6), (7, 12), (1, 12)):
            a = real[i, j, lo:hi + 1, 0].sum(); n = real[i, j, lo:hi + 1, 1].sum(); v = nul[:, i, j, lo:hi + 1].sum(1)
            print(f"   {lo}-{hi} apart: {int(a)} / {int(n)} ({100 * a / n:.2f} %; flat {n / N:.1f}; permuted {v.mean():.1f} +- {v.std():.1f}; z {(a - v.mean()) / v.std():+.2f})")
# global baseline: all pairs of equal length, by parity kind
print("global: all pairs of words of the same length anywhere (places 0-4)")
for nm, sel in (("even-sum", beta == 0), ("odd-sum", beta == 1), ("all", np.ones(nw, bool))):
    tot = 0; pairs = 0
    for l in np.unique(L[sel]):
        Y = X0[sel & (L == l)]
        for p in range(min(l, M)):
            t = np.bincount(Y[:, p], minlength=N); tot += (t * (t - 1) // 2).sum(); pairs += len(Y) * (len(Y) - 1) // 2
    print(f"   {nm}: {tot} of {pairs} ({100 * tot / pairs:.3f} %; flat {100 / N:.3f} %; z {(tot - pairs / N) / np.sqrt(pairs / N):+.1f} if independent)")
    for l in (1, 2, 3, 4, 5, 6):
        Y = X0[sel & (L == l)]; tot = 0; pairs = 0
        for p in range(min(l, M)):
            t = np.bincount(Y[:, p], minlength=N); tot += (t * (t - 1) // 2).sum(); pairs += len(Y) * (len(Y) - 1) // 2
        print(f"      length {l}: {100 * tot / max(pairs, 1):.3f} % ({len(Y)} words)")
