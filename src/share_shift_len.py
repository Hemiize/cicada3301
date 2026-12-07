"""Equal-length words do not share at the same place.  Do they share at a shifted place?
Pairs of words of one parity class up to K text words apart; runes at place j of the first and
place k of the second (j, k < 6); agreement by shift k - j, for equal-length pairs, pairs whose
lengths differ by 1, 2, 3+, each against the flat rate and against a permutation null (words
permuted among slots of the same parity and length; 300 permutations)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
N = 29; PAD = -1; M = 6; K = 5
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); ws = np.add.reduceat(c, first); beta = ws % 2
X = np.full((nw, M), PAD)
for q in range(nw): X[q, :min(L[q], M)] = c[first[q]:first[q] + min(L[q], M)]
rng = np.random.default_rng(3)


def stat(Xc, pos, Lc):
    """counts[dl class, shift] for pairs up to K text words apart."""
    out = np.zeros((4, 2 * M - 1)); tot = np.zeros((4, 2 * M - 1))
    n = len(pos)
    for step in range(1, K + 1):
        for off in range(1, step + 1):
            pass
    for g in range(1, 6):   # g-th next word of the class
        a = np.arange(n - g); b = a + g; ok = pos[b] - pos[a] <= K
        a = a[ok]; b = b[ok]
        dl = np.minimum(np.abs(Lc[a] - Lc[b]), 3)
        for j in range(M):
            for k in range(M):
                va = Xc[a, j]; vb = Xc[b, k]; m = (va != PAD) & (vb != PAD); e = m & (va == vb)
                np.add.at(out, (dl[e], np.full(e.sum(), k - j + M - 1)), 1); np.add.at(tot, (dl[m], np.full(m.sum(), k - j + M - 1)), 1)
    return out, tot


for cls in (0, 1):
    pos = np.flatnonzero(beta == cls); Lc = L[pos]; Xc = X[pos]
    real, tot = stat(Xc, pos, Lc)
    groups = [np.flatnonzero(Lc == l) for l in np.unique(Lc)]
    nul = []
    for _ in range(300):
        p = np.arange(len(pos))
        for g in groups: p[g] = g[rng.permutation(len(g))]
        nul.append(stat(Xc[p], pos, Lc)[0])
    nul = np.array(nul); mu = nul.mean(0); sd = nul.std(0) + 1e-9
    print(f"{'even' if cls == 0 else 'odd'}-sum words, pairs up to {K} text words apart: z against the permutation null (count / null mean)")
    print("   shift k-j:      " + "".join(f"{s:+12d}" for s in range(-3, 4)))
    for d, name in enumerate(("equal length", "lengths differ by 1", "differ by 2", "differ by 3+")):
        print(f"   {name:20s}" + "".join(f"  {(real[d, s + M - 1] - mu[d, s + M - 1]) / sd[d, s + M - 1]:+5.1f} ({int(real[d, s + M - 1])}/{mu[d, s + M - 1]:.0f})" for s in range(-3, 4)))
