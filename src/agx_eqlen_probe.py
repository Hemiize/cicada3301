"""agx: where does the equal-length deficit sit?  For every word, the m-th previous word of the same
length (m = 1..4, at most 30 text words back), same-place agreement at places 0..4 (and all
places), split by the parity classes of the two words.  Null: words dealt out again among slots of
the same parity and length (500 deals).  Also the same for the m-th previous word of length L +- 1
as a comparison."""
import sys, os
sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, agx_lib as A
rng = np.random.default_rng(7)
W = A.real_words(); n = len(W); Lw = np.array([len(x) for x in W]); beta = np.array([int(x.sum()) % 2 for x in W])
MM = 14; PAD = -1
X = np.full((n, MM), PAD)
for i, x in enumerate(W): X[i, :min(len(x), MM)] = x[:MM]
DMAX = 30


def pairs(rel):
    """list of (i, j, m) with j < i, j the m-th previous word with Lw[j] == Lw[i] + rel"""
    P = []
    for i in range(n):
        m = 0
        for j in range(i - 1, max(-1, i - DMAX - 1), -1):
            if Lw[j] == Lw[i] + rel:
                m += 1; P.append((i, j, m))
                if m == 4: break
    return np.array(P)


def stat(Xp, P):
    i, j, m = P[:, 0], P[:, 1], P[:, 2]
    e = (Xp[i] == Xp[j]) & (Xp[i] != PAD)
    out = []
    for mm in (1, 2, 3, 4):
        s = m == mm
        for bc in ((0, 0), (1, 1), (0, 1), (1, 0)):
            t = s & (beta[i] == bc[0]) & (beta[j] == bc[1])
            out.append([e[t][:, :5].sum(), e[t][:, 0].sum(), e[t].sum()])
    return np.array(out, float)


grp = {}
for k in range(n): grp.setdefault((beta[k], Lw[k]), []).append(k)
grp = [np.array(g) for g in grp.values()]
for rel, lab in ((0, "same length"), (1, "previous word one rune shorter (Lprev = L+1 counted from the later word: later is shorter)"), (-1, "previous word one rune longer than... (Lprev = L-1)")):
    P = pairs(rel); R = stat(X, P); nul = []
    for _ in range(500):
        p = np.arange(n)
        for g in grp: p[g] = g[rng.permutation(len(g))]
        nul.append(stat(X[p], P))
    nul = np.array(nul); mu = nul.mean(0); sd = nul.std(0) + 1e-9
    print(f"== {lab}: {len(P)} pairs")
    r = 0
    for mm in (1, 2, 3, 4):
        for bc in ("even-even", "odd-odd", "later even / earlier odd", "later odd / earlier even"):
            print(f"   m={mm} {bc:26s} places0-4 {int(R[r,0]):4d} vs {mu[r,0]:6.1f} (z {(R[r,0]-mu[r,0])/sd[r,0]:+.2f})   place0 {int(R[r,1]):3d} vs {mu[r,1]:5.1f} (z {(R[r,1]-mu[r,1])/sd[r,1]:+.2f})   all places {int(R[r,2]):4d} vs {mu[r,2]:6.1f} (z {(R[r,2]-mu[r,2])/sd[r,2]:+.2f})")
            r += 1
    # pooled over m and parity
    for nm, rows in (("all m, all parities", list(range(16))), ("m=1 all parities", [0, 1, 2, 3]), ("all m, odd-odd", [1, 5, 9, 13]), ("all m, even-even", [0, 4, 8, 12]), ("all m, mixed", [2, 3, 6, 7, 10, 11, 14, 15])):
        v = R[rows, 0].sum(); nv = nul[:, rows, 0].sum(1)
        v2 = R[rows, 2].sum(); nv2 = nul[:, rows, 2].sum(1)
        print(f"   POOLED {nm:22s} places0-4 {int(v)} vs {nv.mean():.1f} +- {nv.std():.1f} (z {(v-nv.mean())/nv.std():+.2f})   all places {int(v2)} vs {nv2.mean():.1f} (z {(v2-nv2.mean())/nv2.std():+.2f})")
