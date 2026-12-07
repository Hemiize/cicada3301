"""Nearby odd-sum words of equal length almost never begin with the same rune (2 of 527 pairs up
to five text words apart; flat chance 18).  Check: (1) permutation null (words permuted among
slots of the same parity and length; 2,000 permutations) for each class pair and place 0-3;
(2) by distance in text words 1..30, equal-length pairs, place 0, each class pair;
(3) by word length; (4) by section; (5) the same statistic for the LAST rune and for place 0
of pairs of different length; (6) how many such tables were looked at."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
N = 29; PAD = -1; M = 4
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]; sec = Ly["sec"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); ws = np.add.reduceat(c, first); beta = ws % 2
wsec = sec[first]
X = np.full((nw, M + 1), PAD)
for q in range(nw):
    X[q, :min(L[q], M)] = c[first[q]:first[q] + min(L[q], M)]; X[q, M] = c[first[q] + L[q] - 1]   # column M = last rune
rng = np.random.default_rng(11)
K = 5


def counts(Xp, K=K, eqlen=True):
    """[class pair EE, OO, EO][column] agreements for pairs up to K apart with equal (or different) length."""
    out = np.zeros((3, M + 1)); tot = np.zeros((3, M + 1))
    for d in range(1, K + 1):
        a = np.arange(nw - d); b = a + d
        m0 = (L[a] == L[b]) if eqlen else (L[a] != L[b])
        pc = np.where((beta[a] == 0) & (beta[b] == 0), 0, np.where((beta[a] == 1) & (beta[b] == 1), 1, 2))
        for col in range(M + 1):
            va = Xp[a, col]; vb = Xp[b, col]; m = m0 & (va != PAD) & (vb != PAD); e = m & (va == vb)
            out[:, col] += np.bincount(pc[e], minlength=3); tot[:, col] += np.bincount(pc[m], minlength=3)
    return out, tot


groups = {}
for q in range(nw): groups.setdefault((beta[q], L[q]), []).append(q)
groups = [np.array(g) for g in groups.values()]
def perm():
    p = np.arange(nw)
    for g in groups: p[g] = g[rng.permutation(len(g))]
    return X[p]

for eqlen in (True, False):
    real, tot = counts(X, eqlen=eqlen)
    nul = np.array([counts(perm(), eqlen=eqlen)[0] for _ in range(2000)])
    mu = nul.mean(0); sd = nul.std(0)
    print(f"pairs up to {K} text words apart, {'EQUAL' if eqlen else 'DIFFERENT'} length: agreements / pairs, permutation mean +- sd, z, share of permutations at or below the real count")
    for i, name in enumerate(("even-even", "odd-odd", "even-odd")):
        for col in range(M + 1):
            print(f"   {name:9s} {'place ' + str(col) if col < M else 'last   '}: {int(real[i, col]):4d} / {int(tot[i, col]):5d}   {mu[i, col]:6.1f} +- {sd[i, col]:4.1f}   z {(real[i, col] - mu[i, col]) / sd[i, col]:+5.2f}   P(<=) {(nul[:, i, col] <= real[i, col]).mean():.4f}")
print("odd-odd, equal length, place 0, by distance in text words (agreements / pairs):")
line = ""
for d in range(1, 31):
    a = np.arange(nw - d); b = a + d; m = (L[a] == L[b]) & (beta[a] == 1) & (beta[b] == 1)
    line += f"  {d}: {(X[a, 0] == X[b, 0])[m].sum()}/{m.sum()}"
print(line)
print("even-even, equal length, place 0, by distance:")
line = ""
for d in range(1, 31):
    a = np.arange(nw - d); b = a + d; m = (L[a] == L[b]) & (beta[a] == 0) & (beta[b] == 0)
    line += f"  {d}: {(X[a, 0] == X[b, 0])[m].sum()}/{m.sum()}"
print(line)
print("odd-odd, equal length, place 0, pairs up to 5 apart, by section and by length:")
tb = {}; tl = {}
for d in range(1, K + 1):
    for a in range(nw - d):
        b = a + d
        if L[a] == L[b] and beta[a] == 1 and beta[b] == 1:
            e = X[a, 0] == X[b, 0]
            t = tb.setdefault(int(wsec[a]), [0, 0]); t[0] += e; t[1] += 1
            t = tl.setdefault(int(L[a]), [0, 0]); t[0] += e; t[1] += 1
            if e: print(f"      agreeing pair: words {a} and {b} (section {wsec[a]}), " + "-".join(lp.LAT[v] for v in c[first[a]:first[a] + L[a]]) + " | " + "-".join(lp.LAT[v] for v in c[first[b]:first[b] + L[b]]))
print("   by section: " + "  ".join(f"{k}: {v[0]}/{v[1]}" for k, v in sorted(tb.items())))
print("   by length:  " + "  ".join(f"{k}: {v[0]}/{v[1]}" for k, v in sorted(tl.items())))
# odd-odd equal-length place 0 in terms of odd-word distance (ignoring even words between)
od = np.flatnonzero(beta == 1)
line = "odd-odd, equal length, place 0, by distance counted in odd-sum words:"
for g in range(1, 13):
    a = od[:-g]; b = od[g:]; m = L[a] == L[b]
    line += f"  {g}: {(X[a, 0] == X[b, 0])[m].sum()}/{m.sum()}"
print(line)
