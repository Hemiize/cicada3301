"""Do different hot stretches share a key with each other?  Hot stretches = merged windows of 8
even-sum words above z = 3 (and 2.5).  For every pair of stretches: same-place coincidences
between the words of one and the words of the other.  Null: the stretches keep their slots, the
even-sum words outside and inside are permuted among slots of the same length (so a stretch is
then a random set of words of the same lengths).  Also: all hot words against each other pooled,
and hot words against cold words far away."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]; sec = Ly["sec"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); ws = np.add.reduceat(c, first); beta = ws % 2; wsec = sec[first]
M = 8; PAD = -1; W = 8
X = np.full((nw, M), PAD)
for k in range(nw): X[k, :min(L[k], M)] = c[first[k]:first[k] + min(L[k], M)]
ev = np.flatnonzero(beta == 0); Y = X[ev]; Ls = L[ev]; ne = len(ev)
rng = np.random.default_rng(61)
def perm(Z):
    Q = Z.copy()
    for l in np.unique(Ls):
        ix = np.flatnonzero(Ls == l); Q[ix] = Z[rng.permutation(ix)]
    return Q
def win(Z):
    tot = np.zeros(len(Z) - W + 1)
    for g in range(1, W):
        a, b = Z[:-g], Z[g:]; e = ((a == b) & (a != PAD) & (b != PAD)).sum(1).astype(float); cs = np.r_[0, np.cumsum(e)]
        tot += cs[np.arange(len(Z) - W + 1) + W - g] - cs[np.arange(len(Z) - W + 1)]
    return tot
T = win(Y); nulls = np.array([win(perm(Y)) for _ in range(300)]); z = (T - nulls.mean(0)) / np.maximum(nulls.std(0), 1e-9)
def cross(A, B):
    eq = (A[:, None, :] == B[None, :, :]) & (A[:, None, :] != PAD) & (B[None, :, :] != PAD); return int(eq.sum())
for cut in (3.0, 2.5):
    hot = np.zeros(ne, bool)
    for s in np.flatnonzero(z > cut): hot[s:s + W] = True
    # merge into stretches
    edges = np.flatnonzero(np.diff(np.r_[0, hot.astype(int), 0])); st = list(zip(edges[::2], edges[1::2]))
    print(f"cut z = {cut}: {len(st)} hot stretches, {hot.sum()} even-sum words: " + ", ".join(f"{ev[a]}-{ev[b - 1]}" for a, b in st))
    def allcross(Z):
        out = np.zeros((len(st), len(st)))
        for i in range(len(st)):
            for j in range(i + 1, len(st)): out[i, j] = cross(Z[st[i][0]:st[i][1]], Z[st[j][0]:st[j][1]])
        return out
    R = allcross(Y); NN = np.array([allcross(perm(Y)) for _ in range(300)]); mu = NN.mean(0); sd = NN.std(0); iu = np.triu_indices(len(st), 1)
    Z = (R[iu] - mu[iu]) / np.maximum(sd[iu], 1e-9); Zn = (NN[:, iu[0], iu[1]] - mu[iu]) / np.maximum(sd[iu], 1e-9)
    print(f"   pairs of stretches: {len(Z)}; pooled coincidences {int(R[iu].sum())} against {NN[:, iu[0], iu[1]].sum(1).mean():.1f} ± {NN[:, iu[0], iu[1]].sum(1).std():.1f}; z mean {Z.mean():+.2f}, sd {Z.std():.2f} (null sd {Zn.std(1).mean():.2f} ± {Zn.std(1).std():.2f}); largest z {Z.max():+.2f} (null largest {Zn.max(1).mean():.2f} ± {Zn.max(1).std():.2f}); pairs above z = 3: {(Z > 3).sum()} (null {(Zn > 3).sum(1).mean():.2f})")
    top = np.argsort(-Z)[:6]
    for t in top:
        i, j = iu[0][t], iu[1][t]; print(f"      z {Z[t]:+.1f}: stretch {ev[st[i][0]]}-{ev[st[i][1] - 1]} with {ev[st[j][0]]}-{ev[st[j][1] - 1]}: {int(R[i, j])} against {mu[i, j]:.1f}")
    sys.stdout.flush()
# blocks of 8 even-sum words over the whole text: is the spread of the cross counts wider than chance (keys that come back)?
B = [(s, s + W) for s in range(0, ne - W + 1, W)]
def blockcross(Z):
    nb = len(B); out = []
    Zb = np.array([Z[a:b] for a, b in B])                        # nb x W x M
    for i in range(nb - 3):
        A = Zb[i]; Rst = Zb[i + 3:]                             # skip neighbours
        eq = (A[None, :, None, :] == Rst[:, None, :, :]) & (A[None, :, None, :] != PAD) & (Rst[:, None, :, :] != PAD)
        out.append(eq.sum((1, 2, 3)))
    return np.concatenate(out)
r = blockcross(Y); rn = [blockcross(perm(Y)) for _ in range(60)]
print(f"blocks of 8 even-sum words, all pairs of blocks at least 3 blocks apart ({len(r)} pairs): mean {r.mean():.3f} (null {np.mean([x.mean() for x in rn]):.3f}); variance {r.var():.3f} (null {np.mean([x.var() for x in rn]):.3f} ± {np.std([x.var() for x in rn]):.3f}); pairs with 14 or more: {(r >= 14).sum()} (null {np.mean([(x >= 14).sum() for x in rn]):.1f} ± {np.std([(x >= 14).sum() for x in rn]):.1f}); largest {r.max()} (null {np.mean([x.max() for x in rn]):.1f})")
