"""Hot stretches: windows of W consecutive even-sum words; same-place coincidences among all pairs
in the window.  Is the excess carried by a few windows with one common key or spread thin?
Null: even-sum words permuted among even-sum slots of the same length (500 times)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]; sec = Ly["sec"]; cl = Ly["cl"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); ws = np.add.reduceat(c, first); beta = ws % 2
wsec = sec[first]; wcl = wsec * 10000 + cl[first]; _, clid = np.unique(wcl, return_inverse=True)
M = 8; PAD = -1
X = np.full((nw, M), PAD)
for k in range(nw): X[k, :min(L[k], M)] = c[first[k]:first[k] + min(L[k], M)]
ev = np.flatnonzero(beta == 0); Y = X[ev]; Ls = L[ev]; ne = len(ev)
rng = np.random.default_rng(31)
def perm(Y):
    Z = Y.copy()
    for l in np.unique(Ls):
        ix = np.flatnonzero(Ls == l); Z[ix] = Y[rng.permutation(ix)]
    return Z
def win(Z, W):
    """coincidences among all pairs in each window of W words: via pair counts at lags 1..W-1"""
    tot = np.zeros(ne - W + 1)
    for g in range(1, W):
        a, b = Z[:-g], Z[g:]; e = ((a == b) & (a != PAD) & (b != PAD)).sum(1).astype(float)      # pair (i, i+g)
        cs = np.r_[0, np.cumsum(e)]
        # pair (i, i+g) lies in window s if s <= i and i+g <= s+W-1  ->  i in [s, s+W-1-g]
        tot += cs[np.arange(ne - W + 1) + W - g] - cs[np.arange(ne - W + 1)]
    return tot
def npairs(W):
    tot = np.zeros(ne - W + 1)
    for g in range(1, W):
        a, b = Y[:-g], Y[g:]; e = ((a != PAD) & (b != PAD)).sum(1).astype(float); cs = np.r_[0, np.cumsum(e)]
        tot += cs[np.arange(ne - W + 1) + W - g] - cs[np.arange(ne - W + 1)]
    return tot
for W in (5, 8, 12):
    N = npairs(W); T = win(Y, W); nulls = np.array([win(perm(Y), W) for _ in range(500)])
    mu = nulls.mean(0); sd = nulls.std(0); z = (T - mu) / np.maximum(sd, 1e-9); zn = (nulls - mu) / np.maximum(sd, 1e-9)
    print(f"windows of {W} even-sum words: mean coincidences {T.mean():.2f} (permuted {nulls.mean():.2f}); variance {T.var():.2f} (permuted {nulls.var(1).mean():.2f} ± {nulls.var(1).std():.2f}); largest z {z.max():.2f} (permuted {zn.max(1).mean():.2f} ± {zn.max(1).std():.2f}, largest {zn.max():.2f})")
    for thr in (2, 3, 4):
        print(f"   windows with z > {thr}: {(z > thr).sum()} (permuted {(zn > thr).sum(1).mean():.1f} ± {(zn > thr).sum(1).std():.1f})")
    # histogram of counts
    hi = int(max(T.max(), nulls.max())) + 1; h = np.bincount(T.astype(int), minlength=hi + 1); hn = np.array([np.bincount(x.astype(int), minlength=hi + 1) for x in nulls]).mean(0)
    print("   count: windows (permuted mean):  " + "  ".join(f"{v}: {h[v]} ({hn[v]:.0f})" for v in range(min(hi + 1, 16))))
    # top non-overlapping windows
    order = np.argsort(-z); used = np.zeros(ne, bool); shown = 0
    for s in order:
        if used[s:s + W].any(): continue
        used[s:s + W] = True; shown += 1
        print(f"   z {z[s]:+.1f}: {int(T[s])} of {int(N[s])} pairs, text words {ev[s]}..{ev[s + W - 1]} (section {wsec[ev[s]]}): " + "  ".join("-".join(lp.LAT[v] for v in Y[i] if v != PAD) for i in range(s, s + W)))
        if shown >= 8: break
    # what is left when the hottest windows are taken out
    if W == 8:
        for cut in (3.0, 2.5):
            hot = np.zeros(ne, bool)
            for s in np.flatnonzero(z > cut): hot[s:s + W] = True
            def pooled(Z, mask):
                e = n = 0
                for g in range(1, 7):
                    a, b = Z[:-g], Z[g:]; ok = (a != PAD) & (b != PAD) & (~(mask[:-g] & mask[g:]))[:, None]; e += ((a == b) & ok).sum(); n += ok.sum()
                return e, n
            e, n = pooled(Y, hot); en = np.array([pooled(perm(Y), hot)[0] for _ in range(300)])
            print(f"   without pairs inside windows above z = {cut} ({hot.sum()} words): k = 1..6: {e} of {n} ({100 * e / n:.2f} %); permuted {en.mean():.1f} ± {en.std():.1f}; z {(e - en.mean()) / en.std():+.2f}")
    sys.stdout.flush()
