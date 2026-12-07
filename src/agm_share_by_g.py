"""Same-place sharing between even-sum words by distance g (in even-sum words, 1..10) and by distance in
text words; also odd-sum words.  Null: permutation among same-parity slots of the same length (1,000x)."""
import sys, os; sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cumsum_key as CK
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
beta = np.add.reduceat(c, first) % 2
rng = np.random.default_rng(29); M = 15; PAD = -1
for cls in (0, 1):
    idx = np.flatnonzero(beta == cls); Ls = L[idx]
    X = np.full((len(idx), M), PAD)
    for k, i in enumerate(idx): X[k, :min(L[i], M)] = c[first[i]:first[i] + min(L[i], M)]
    def st(Y):
        out = []
        for g in range(1, 11):
            a, b = Y[:-g], Y[g:]; ok = (a != PAD) & (b != PAD); out.append(int(((a == b) & ok).sum()))
        return np.array(out)
    def perm(Y):
        Z = Y.copy()
        for l in np.unique(Ls):
            ix = np.flatnonzero(Ls == l); Z[ix] = Y[rng.permutation(ix)]
        return Z
    r = st(X); nl = np.array([st(perm(X)) for _ in range(1000)])
    print(f"{'even' if cls == 0 else 'odd'}-sum words, by distance g in same-class words:")
    print("   " + "  ".join(f"g{g+1}: {r[g]} ({nl[:,g].mean():.0f}, z {(r[g]-nl[:,g].mean())/nl[:,g].std():+.1f})" for g in range(10)))
    # text-word distance of pairs at g = 1 (are consecutive even words close or far in the text?)
    d = np.diff(idx); print(f"   text-word gap between consecutive {'even' if cls == 0 else 'odd'} words: mean {d.mean():.2f}")
