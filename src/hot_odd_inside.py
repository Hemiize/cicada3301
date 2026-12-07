"""Inside the hot stretches (found from the even-sum words alone): do the odd-sum words that stand
between them share runes at the same place among themselves, or with the even-sum words?  And are
hot stretches richer in even-sum words?  Null: odd-sum words permuted among odd-sum slots of the
same length (keeps the hot ranges, which were chosen from the even-sum words only)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); ws = np.add.reduceat(c, first); beta = ws % 2
M = 8; PAD = -1; W = 8
X = np.full((nw, M), PAD)
for k in range(nw): X[k, :min(L[k], M)] = c[first[k]:first[k] + min(L[k], M)]
ev = np.flatnonzero(beta == 0); od = np.flatnonzero(beta == 1); Y = X[ev]; Ls = L[ev]; ne = len(ev)
rng = np.random.default_rng(51)
def perm_in(Z, G):
    Q = Z.copy()
    for l in np.unique(G):
        ix = np.flatnonzero(G == l); Q[ix] = Z[rng.permutation(ix)]
    return Q
def win(Z):
    tot = np.zeros(len(Z) - W + 1)
    for g in range(1, W):
        a, b = Z[:-g], Z[g:]; e = ((a == b) & (a != PAD) & (b != PAD)).sum(1).astype(float); cs = np.r_[0, np.cumsum(e)]
        tot += cs[np.arange(len(Z) - W + 1) + W - g] - cs[np.arange(len(Z) - W + 1)]
    return tot
T = win(Y); nulls = np.array([win(perm_in(Y, Ls)) for _ in range(300)]); z = (T - nulls.mean(0)) / np.maximum(nulls.std(0), 1e-9)
for cut in (4.0, 3.0, 2.5, 2.0):
    hot = np.zeros(nw, bool); n_e = 0
    for s in np.flatnonzero(z > cut): hot[ev[s]:ev[s + W - 1] + 1] = True
    he = hot & (beta == 0); ho = hot & (beta == 1)
    print(f"hot windows above z = {cut}: {hot.sum()} words of the text, {he.sum()} even-sum and {ho.sum()} odd-sum ({100 * he.sum() / hot.sum():.1f} % even; whole text {100 * (beta == 0).mean():.1f} %)")
    oi = np.flatnonzero(ho)
    def pairs(Xo, Xe):
        # odd-odd pairs within 12 words, both hot; odd-even pairs within 12 words, both hot
        eoo = noo = eoe = noe = 0
        for g in range(1, 13):
            m = hot[:-g] & hot[g:]
            a, b = Xo[:-g], Xo[g:]; s = m & (beta[:-g] == 1) & (beta[g:] == 1); ok = (a != PAD) & (b != PAD) & s[:, None]; eoo += ((a == b) & ok).sum(); noo += ok.sum()
            for A, B, s in ((Xo[:-g], Xe[g:], m & (beta[:-g] == 1) & (beta[g:] == 0)), (Xe[:-g], Xo[g:], m & (beta[:-g] == 0) & (beta[g:] == 1))):
                ok = (A != PAD) & (B != PAD) & s[:, None]; eoe += ((A == B) & ok).sum(); noe += ok.sum()
        return eoo, noo, eoe, noe
    eoo, noo, eoe, noe = pairs(X, X)
    res = []
    grp = np.where(beta == 1, L, -1)
    for _ in range(400):
        Q = X.copy()
        for l in np.unique(L[od]):
            ix = od[L[od] == l]; Q[ix] = X[rng.permutation(ix)]
        r = pairs(Q, X); res.append((r[0], r[2]))
    res = np.array(res)
    print(f"   odd-sum with odd-sum inside hot ranges: {eoo} of {noo} ({100 * eoo / max(noo, 1):.2f} %); permuted {res[:, 0].mean():.1f} ± {res[:, 0].std():.1f}; z {(eoo - res[:, 0].mean()) / res[:, 0].std():+.2f}")
    print(f"   odd-sum with even-sum inside hot ranges: {eoe} of {noe} ({100 * eoe / max(noe, 1):.2f} %); permuted {res[:, 1].mean():.1f} ± {res[:, 1].std():.1f}; z {(eoe - res[:, 1].mean()) / res[:, 1].std():+.2f}")
# even density null: how even-rich are windows chosen at random?  (span of 8 even words)
span = ev[W - 1:] - ev[:-(W - 1)] + 1
print(f"text words spanned by 8 even-sum words: all windows mean {span.mean():.2f}; windows above z = 3: {span[z > 3].mean():.2f}; above z = 4: {span[z > 4].mean():.2f}; sd over all windows {span.std():.2f}")
