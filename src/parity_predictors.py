"""First outside correlate of the parity flag?  Among equal-length pairs up to five words apart
that begin with the same rune, the LATER word is even-sum 47 times of 64.
Here: P(word is even-sum) given that it agrees with one of the previous K words (K = 5) at
place j, split by equal / different length and by the parity of the earlier word; the same
looking forward (agreement with one of the next 5 words); permutation null (words permuted
among slots of the same parity and length keeps every word's parity and runes, breaks the
neighbourhood).  Places 0-3 and the last rune."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
N = 29; PAD = -1; M = 4; K = 5
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); ws = np.add.reduceat(c, first); beta = ws % 2
X = np.full((nw, M + 1), PAD)
for q in range(nw):
    X[q, :min(L[q], M)] = c[first[q]:first[q] + min(L[q], M)]; X[q, M] = c[first[q] + L[q] - 1]
rng = np.random.default_rng(2)
groups = {}
for q in range(nw): groups.setdefault((beta[q], L[q]), []).append(q)
groups = [np.array(g) for g in groups.values()]


def stat(Xp, Lp, bp):
    """for each column and length relation: [words that agree with an earlier word within K, of these even] looking back and forward"""
    out = np.zeros((M + 1, 2, 2, 2))   # column, eq/diff, back/forward, [n, even]
    for col in range(M + 1):
        for rel in (0, 1):
            hb = np.zeros(nw, bool); hf = np.zeros(nw, bool)
            for d in range(1, K + 1):
                a = np.arange(nw - d); b = a + d
                m = (Xp[a, col] == Xp[b, col]) & (Xp[a, col] != PAD) & ((Lp[a] == Lp[b]) if rel == 0 else (Lp[a] != Lp[b]))
                hb[b[m]] = True; hf[a[m]] = True
            out[col, rel, 0] = (hb.sum(), (hb & (bp == 0)).sum()); out[col, rel, 1] = (hf.sum(), (hf & (bp == 0)).sum())
    return out


real = stat(X, L, beta)
nul = []
for _ in range(1000):
    p = np.arange(nw)
    for g in groups: p[g] = g[rng.permutation(len(g))]
    nul.append(stat(X[p], L, beta))
nul = np.array(nul)
print(f"words that agree with a word up to {K} before (back) or after (forward) at one place: number, of these even-sum, permutation mean +- sd of the even count given the same procedure, z")
for col in range(M + 1):
    for rel in (0, 1):
        for dr in (0, 1):
            n, e = real[col, rel, dr]; share = nul[:, col, rel, dr, 1] / np.maximum(nul[:, col, rel, dr, 0], 1)
            print(f"   {'place ' + str(col) if col < M else 'last   '}  {'equal length    ' if rel == 0 else 'different length'}  {'back   ' if dr == 0 else 'forward'}: {int(n):4d} words, {int(e):4d} even ({100 * e / n:.1f} %)   null share {100 * share.mean():.1f} +- {100 * share.std():.1f} %   z {(e / n - share.mean()) / share.std():+.2f}")
