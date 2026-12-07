"""Break-down of the same-place sharing between a short (1-2 rune) even-sum word and a nearby longer even-sum
word: by short length, by place, by distance g (in even-sum words), by order (short first or second),
and whether the long word is directly adjacent in the text.  Null: permutation among even-sum slots of
the same length (1,000x).  Also the rune values involved."""
import sys, os; sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, lp, cumsum_key as CK
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
ws = np.add.reduceat(c, first); beta = ws % 2
rng = np.random.default_rng(23)
M = 15; PAD = -1; K = 6
idx = np.flatnonzero(beta == 0); Ls = L[idx]
X = np.full((len(idx), M), PAD)
for k, i in enumerate(idx): X[k, :min(L[i], M)] = c[first[i]:first[i] + min(L[i], M)]
def cells(X):
    """dict of counts keyed by (shortlen, place, g, order)"""
    out = {}
    for g in range(1, K + 1):
        a, b = X[:-g], X[g:]; la, lb = Ls[:-g], Ls[g:]
        for order, (s_is_a) in (("short first", True), ("short second", False)):
            sel = (la <= 2) & (lb >= 3) if s_is_a else (lb <= 2) & (la >= 3)
            for p in (0, 1):
                ok = sel & (a[:, p] != PAD) & (b[:, p] != PAD)
                sl = la if s_is_a else lb
                for sl_ in (1, 2):
                    m = ok & (sl == sl_)
                    out[(sl_, p, g, order)] = int((a[m, p] == b[m, p]).sum())
    return out
def perm(X):
    Z = X.copy()
    for l in np.unique(Ls):
        ix = np.flatnonzero(Ls == l); Z[ix] = X[rng.permutation(ix)]
    return Z
real = cells(X); keys = list(real)
nl = [cells(perm(X)) for _ in range(1000)]
def agg(f):
    r = sum(v for k, v in real.items() if f(k)); n = np.array([sum(v for k, v in q.items() if f(k)) for q in nl])
    return f"{r:4d}  null {n.mean():6.1f} ± {n.std():4.1f}  z {(r - n.mean()) / n.std():+.2f}"
print("short even word vs longer even word, same place")
for sl_ in (1, 2): print(f"   short length {sl_}: " + agg(lambda k: k[0] == sl_))
for p in (0, 1): print(f"   place {p}: " + agg(lambda k: k[1] == p))
for o in ("short first", "short second"): print(f"   {o}: " + agg(lambda k: k[3] == o))
for g in range(1, K + 1): print(f"   g = {g}: " + agg(lambda k: k[2] == g))
# which runes: matched values at place 0 for short words
cnt = np.zeros(29, int)
for g in range(1, K + 1):
    a, b = X[:-g], X[g:]
    for s_is_a in (True, False):
        sel = (Ls[:-g] <= 2) & (Ls[g:] >= 3) if s_is_a else (Ls[g:] <= 2) & (Ls[:-g] >= 3)
        m = sel & (a[:, 0] == b[:, 0]); cnt += np.bincount(a[m, 0], minlength=29)
print("   matched runes at place 0: " + " ".join(f"{lp.LAT[v]}:{cnt[v]}" for v in np.argsort(-cnt)[:12]))
# rune distribution of 1- and 2-rune even words at place 0 vs all
for sl_ in (1, 2):
    v = X[Ls == sl_, 0]; h = np.bincount(v, minlength=29)
    print(f"   place-0 runes of {sl_}-rune even words (n {len(v)}): " + " ".join(f"{lp.LAT[k]}:{h[k]}" for k in np.argsort(-h)[:10]) + f"  IoCx29 {29*(h*(h-1)).sum()/(len(v)*(len(v)-1)):.2f}")
for sl_ in (1, 2):
    sel = (beta == 1) & (L == sl_); v = c[first[sel]]; h = np.bincount(v, minlength=29)
    print(f"   place-0 runes of {sl_}-rune odd words (n {len(v)}): " + " ".join(f"{lp.LAT[k]}:{h[k]}" for k in np.argsort(-h)[:10]) + f"  IoCx29 {29*(h*(h-1)).sum()/(len(v)*(len(v)-1)):.2f}")
