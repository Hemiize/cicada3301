"""Retry/null models predict links between an odd-sum word and the even-sum word that follows it (the
'successful attempt'): same length, or shared runes at the same place.  Tests:
1. P(length of odd word == length of the next even-sum word), also the previous even-sum word, the next
   word of any kind; null: odd-sum words permuted among odd-sum slots (keeps the parity sequence), 2,000x.
2. For odd word followed (directly or after more odd words) by an even word of the same length: same-place
   equal runes, and equal runes after adding a per-pair constant (best constant), against the null.
3. Run lengths of odd words between even words by the length of the closing even word.
Planted control: a text where each odd word is a random word of the same length as the next even word."""
import sys, os; sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, lp, cumsum_key as CK
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]; sec = Ly["sec"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
ws = np.add.reduceat(c, first); beta = ws % 2; wsec = sec[first]
words = [c[first[i]:first[i] + L[i]] for i in range(nw)]
rng = np.random.default_rng(13)
def nxt_even(beta):
    ne = np.full(nw, -1); last = -1
    for i in range(nw - 1, -1, -1):
        ne[i] = last
        if beta[i] == 0: last = i
    pe = np.full(nw, -1); last = -1
    for i in range(nw):
        pe[i] = last
        if beta[i] == 0: last = i
    return ne, pe
ne, pe = nxt_even(beta)
odd = np.flatnonzero(beta == 1)
def stats(Lv):
    a = odd[ne[odd] >= 0]; b = odd[pe[odd] >= 0]; d = odd[odd + 1 < nw]
    return (np.mean(Lv[a] == Lv[ne[a]]), np.mean(Lv[b] == Lv[pe[b]]), np.mean(Lv[d] == Lv[d + 1]),
            np.mean(np.abs(Lv[a] - Lv[ne[a]])))
real = stats(L)
nul = []
for _ in range(2000):
    Lp = L.copy(); Lp[odd] = L[rng.permutation(odd)]; nul.append(stats(Lp))
nul = np.array(nul)
names = ["odd == next even", "odd == previous even", "odd == next word", "mean |odd - next even|"]
print("1. lengths (odd-sum words permuted among odd-sum slots)")
for k in range(4):
    print(f"   {names[k]:24s} real {real[k]:.4f}  null {nul[:,k].mean():.4f} ± {nul[:,k].std():.4f}  z {(real[k]-nul[:,k].mean())/nul[:,k].std():+.2f}")
# control
Lc = L.copy()
for i in odd:
    if ne[i] >= 0: Lc[i] = L[ne[i]]
rc = stats(Lc); print(f"   control (odd word takes the next even word's length): odd == next even {rc[0]:.3f}")
# also even words: does the even word equal the next odd? (symmetry check)
print("2. odd word vs. the next even-sum word of the same length: same-place equal runes")
def pairs(beta_ne):
    e = n = 0; best = 0
    for i in odd:
        j = beta_ne[i]
        if j >= 0 and L[i] == L[j] and L[i] >= 2:
            x, y = words[i], words[j]; e += int((x == y).sum()); n += len(x)
            best += np.bincount((y - x) % 29, minlength=29).max()
    return e, n, best
e, n, best = pairs(ne)
nl = []
for _ in range(500):
    perm = odd.copy();
    # pair each odd word with a random even word of the same length in the same section
    e2 = n2 = b2 = 0
    for i in odd:
        if ne[i] >= 0 and L[i] == L[ne[i]] and L[i] >= 2:
            cand = np.flatnonzero((beta == 0) & (L == L[i]) & (wsec == wsec[i]))
            j = cand[rng.integers(len(cand))]; x, y = words[i], words[j]
            e2 += int((x == y).sum()); n2 += len(x); b2 += np.bincount((y - x) % 29, minlength=29).max()
    nl.append((e2, b2))
nl = np.array(nl)
print(f"   same place equal: {e}/{n} (null {nl[:,0].mean():.1f} ± {nl[:,0].std():.1f}); best constant per pair: {best} (null {nl[:,1].mean():.1f} ± {nl[:,1].std():.1f})")
print("3. runs of odd words before an even word, by the even word's length")
run = np.zeros(nw, int); r = 0
for i in range(nw):
    if beta[i] == 1: r += 1
    else: run[i] = r; r = 0
for lo, hi in ((1, 1), (2, 2), (3, 3), (4, 4), (5, 6), (7, 15)):
    s = (beta == 0) & (L >= lo) & (L <= hi)
    print(f"   even words of length {lo}-{hi}: mean run of odd words before {run[s].mean():.3f} (n {s.sum()})")
