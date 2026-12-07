"""Pairs of hot stretches that share runes: honest null.  A hot stretch repeats runes inside
itself, so the count between two stretches has a wider spread than between random word sets.
Null here: the runes of the second stretch are relabelled by a random permutation of the 29
runes, a separate one for each place (keeps every stretch's inner pattern exactly, breaks any
real agreement).  P value of each pair from 4,000 relabellings; then: how many pairs have a small
P, against the number expected by chance (P is uniform under the null)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]; sec = Ly["sec"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); ws = np.add.reduceat(c, first); beta = ws % 2
M = 8; PAD = -1; W = 8; NR = 4000
X = np.full((nw, M), PAD)
for k in range(nw): X[k, :min(L[k], M)] = c[first[k]:first[k] + min(L[k], M)]
ev = np.flatnonzero(beta == 0); Y = X[ev]; Ls = L[ev]; ne = len(ev)
rng = np.random.default_rng(71)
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
def hist(A):
    H = np.zeros((M, 29))
    for p in range(M):
        v = A[:, p]; v = v[v != PAD]; H[p] = np.bincount(v, minlength=29)
    return H
def pval(HA, HB):
    real = (HA * HB).sum(); cnt = 0; tot = np.zeros(NR)
    for p in range(M):
        if HA[p].sum() == 0 or HB[p].sum() == 0: continue
        idx = np.argsort(rng.random((NR, 29)), axis=1); tot += (HA[p][None, :] * HB[p][idx]).sum(1)
    return real, tot.mean(), tot.std(), (np.sum(tot >= real) + 1) / (NR + 1)
def run(st, label, show=8):
    Hs = [hist(Y[a:b]) for a, b in st]; res = []
    for i in range(len(st)):
        for j in range(i + 1, len(st)):
            r, mu, sd, p = pval(Hs[i], Hs[j]); res.append((p, r, mu, sd, i, j))
    res.sort(); ps = np.array([r[0] for r in res]); n = len(ps)
    print(f"{label}: {len(st)} stretches, {n} pairs; P below 0.05: {(ps < 0.05).sum()} (expected {0.05 * n:.1f}); below 0.01: {(ps < 0.01).sum()} (expected {0.01 * n:.1f}); below 0.001: {(ps < 0.001).sum()} (expected {0.001 * n:.2f}); pooled real {sum(r[1] for r in res):.0f} against {sum(r[2] for r in res):.1f}")
    for p, r, mu, sd, i, j in res[:show]:
        print(f"      P {p:.4f}: {ev[st[i][0]]}-{ev[st[i][1] - 1]} with {ev[st[j][0]]}-{ev[st[j][1] - 1]}: {int(r)} against {mu:.1f} ± {sd:.1f}")
    return res
for cut in (3.0, 2.5, 2.0):
    hot = np.zeros(ne, bool)
    for s in np.flatnonzero(z > cut): hot[s:s + W] = True
    edges = np.flatnonzero(np.diff(np.r_[0, hot.astype(int), 0])); st = list(zip(edges[::2], edges[1::2]))
    res = run(st, f"hot stretches above z = {cut}")
    if cut == 2.5: keep = (st, res)
    sys.stdout.flush()
# control: the same numbers of stretches of the same sizes placed at random among the cold words
hot = np.zeros(ne, bool)
for s in np.flatnonzero(z > 2.0): hot[s:s + W] = True
cold_starts = [s for s in range(0, ne - 12, 12) if not hot[s:s + 12].any()]
st = [(s, s + 10) for s in rng.choice(cold_starts, min(23, len(cold_starts)), replace=False)]
run(sorted(st), "control: 23 cold stretches of 10 words", show=3)
# all non-overlapping blocks of 8, P values over all block pairs
B = [(s, s + W) for s in range(0, ne - W + 1, W)]; Hs = [hist(Y[a:b]) for a, b in B]; NR = 600; ps = []
for i in range(len(B)):
    for j in range(i + 3, len(B)): ps.append(pval(Hs[i], Hs[j])[3])
ps = np.array(ps); print(f"all blocks of 8 even-sum words, pairs at least 3 blocks apart: {len(ps)}; P below 0.01: {(ps < 0.01).sum()} (expected {0.01 * len(ps):.0f}); P at the floor (1/601): {(ps <= 1 / 601 + 1e-12).sum()} (expected {len(ps) / 601:.0f})")
