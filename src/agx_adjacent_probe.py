"""agx: same-place agreement between words d = 1..4 text words apart (any parity), places 0-4,
split by parity combination and by equal / different length.  Null: words dealt out again among
slots of the same parity and length (500 deals).  Asks whether the deficit next door (fact 5) and
the equal-length deficit (fact 6) are one 'vertical doubles' rule."""
import sys, os
sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, agx_lib as A
rng = np.random.default_rng(8)
W = A.real_words(); n = len(W); Lw = np.array([len(x) for x in W]); beta = np.array([int(x.sum()) % 2 for x in W])
X = np.full((n, 5), -1)
for i, x in enumerate(W): X[i, :min(len(x), 5)] = x[:5]
grp = {}
for k in range(n): grp.setdefault((beta[k], Lw[k]), []).append(k)
grp = [np.array(g) for g in grp.values()]
def stat(Y):
    out = []
    for d in (1, 2, 3, 4):
        a, b = Y[:-d], Y[d:]; e = ((a == b) & (a != -1)); ba, bb = beta[:-d], beta[d:]; eq = Lw[:-d] == Lw[d:]
        for pc in ((0, 0), (1, 1), (0, 1), (1, 0)):
            m = (ba == pc[0]) & (bb == pc[1])
            out += [e[m & eq].sum(), e[m & ~eq].sum(), e[m][:, 0].sum()]
    return np.array(out, float)
R = stat(X); nul = []
for _ in range(500):
    p = np.arange(n)
    for g in grp: p[g] = g[rng.permutation(len(g))]
    nul.append(stat(X[p]))
nul = np.array(nul); mu = nul.mean(0); sd = nul.std(0)
r = 0
for d in (1, 2, 3, 4):
    for pc in ("even-even", "odd-odd", "even then odd", "odd then even"):
        s = f"d={d} {pc:14s}"
        for nm in ("equal length", "different length", "place 0"):
            s += f"   {nm} {int(R[r])} vs {mu[r]:.1f} (z {(R[r]-mu[r])/sd[r]:+.2f})"; r += 1
        print(s)
