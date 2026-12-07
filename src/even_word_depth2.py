"""Follow-up to even_word_depth.py: is the excess of same-place coincidences between nearby
even-sum words real?  Null: the even-sum words are permuted among the even-sum slots of the same
length (keeps the sequence of lengths and of parities exactly), 2,000 times.  Statistic: same-place
equal runes between even-sum words k = 1..K apart (counted in even-sum words).  Also by place, by
word length (shorter word of the pair), by section, and the list of the pairs that share most."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]; sec = Ly["sec"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); ws = np.add.reduceat(c, first); beta = ws % 2; wsec = sec[first]
M = 14; PAD = -1
X = np.full((nw, M), PAD)
for k in range(nw): X[k, :min(L[k], M)] = c[first[k]:first[k] + min(L[k], M)]
rng = np.random.default_rng(3)
def stat(Y, K):
    e = 0; n = 0
    for g in range(1, K + 1):
        a, b = Y[:-g], Y[g:]; ok = (a != PAD) & (b != PAD); e += int(((a == b) & ok).sum()); n += int(ok.sum())
    return e, n
def perm_same_len(Y, Ls):
    Z = Y.copy()
    for l in np.unique(Ls):
        ix = np.flatnonzero(Ls == l); Z[ix] = Y[rng.permutation(ix)]
    return Z
for nm, sel in (("even-sum words", beta == 0), ("odd-sum words", beta == 1), ("all words", np.ones(nw, bool))):
    Y = X[sel]; Ls = L[sel]
    print(nm)
    for K in (3, 6, 10):
        e, n = stat(Y, K); null = np.array([stat(perm_same_len(Y, Ls), K)[0] for _ in range(2000)])
        print(f"   k = 1..{K}: {e} of {n} equal; permuted {null.mean():.1f} ± {null.std():.1f} (largest {null.max()}); z {(e - null.mean()) / null.std():+.2f}; P {(null >= e).mean():.4f}")
    sys.stdout.flush()
Y = X[beta == 0]; Ls = L[beta == 0]; S = wsec[beta == 0]; idx = np.flatnonzero(beta == 0)
K = 6
print(f"even-sum words, k = 1..{K}, by place (permutation null 500):")
for p in range(8):
    Yp = np.full_like(Y, PAD); Yp[:, p] = Y[:, p]; e, n = stat(Yp, K)
    null = []
    for _ in range(500):
        Z = perm_same_len(Y, Ls); Zp = np.full_like(Z, PAD); Zp[:, p] = Z[:, p]; null.append(stat(Zp, K)[0])
    null = np.array(null); print(f"   place {p}: {e} of {n} ({100 * e / n:.2f} %); permuted {null.mean():.1f} ± {null.std():.1f}; z {(e - null.mean()) / null.std():+.2f}")
print("by length of the shorter word of the pair:")
for lo, hi in ((1, 1), (2, 2), (3, 3), (4, 4), (5, 6), (7, 14)):
    e = n = 0
    for g in range(1, K + 1):
        a, b = Y[:-g], Y[g:]; ok = (a != PAD) & (b != PAD); m = np.minimum(Ls[:-g], Ls[g:]); s = (m >= lo) & (m <= hi)
        e += int(((a == b) & ok)[s].sum()); n += int(ok[s].sum())
    # far baseline for the same class
    eb = nb = 0
    for g in range(20, 201, 3):
        a, b = Y[:-g], Y[g:]; ok = (a != PAD) & (b != PAD); m = np.minimum(Ls[:-g], Ls[g:]); s = (m >= lo) & (m <= hi)
        eb += int(((a == b) & ok)[s].sum()); nb += int(ok[s].sum())
    base = eb / nb; print(f"   shorter word {lo}-{hi} runes: {e} of {n} ({100 * e / n:.2f} %), far pairs {100 * base:.2f} %, z {(e - n * base) / (n * base * (1 - base)) ** .5:+.2f}")
print("by section:")
for s in np.unique(S):
    e = n = 0
    for g in range(1, K + 1):
        a, b = Y[:-g], Y[g:]; ok = (a != PAD) & (b != PAD); m = (S[:-g] == s) & (S[g:] == s)
        e += int(((a == b) & ok)[m].sum()); n += int(ok[m].sum())
    print(f"   section {s}: {e} of {n} ({100 * e / n:.2f} %)")
# split in halves of each section: is it everywhere or in runs?
print("in blocks of 100 even-sum words (rate in %, k = 1..6):")
row = []
for b0 in range(0, len(Y) - 100, 100):
    e, n = stat(Y[b0:b0 + 100 + K], K); row.append(f"{100 * e / n:.1f}")
print("   " + " ".join(row))
# pairs sharing most
out = []
for g in range(1, K + 1):
    a, b = Y[:-g], Y[g:]; ok = (a != PAD) & (b != PAD); eq = ((a == b) & ok).sum(1)
    for i in np.flatnonzero(eq >= 3): out.append((int(eq[i]), int(idx[i]), int(idx[i + g]), g))
out.sort(reverse=True)
print(f"pairs of even-sum words (k <= {K}) that share 3 or more runes at the same place: {len(out)}")
for eq, i, j, g in out[:25]:
    print(f"   {eq} shared: word {i} " + "-".join(lp.LAT[v] for v in X[i] if v != PAD) + f"   word {j} " + "-".join(lp.LAT[v] for v in X[j] if v != PAD))
# how many such pairs under the permutation null
cnt = []
for _ in range(300):
    Z = perm_same_len(Y, Ls); k3 = 0
    for g in range(1, K + 1):
        a, b = Z[:-g], Z[g:]; ok = (a != PAD) & (b != PAD); k3 += int((((a == b) & ok).sum(1) >= 3).sum())
    cnt.append(k3)
print(f"   permuted: {np.mean(cnt):.1f} ± {np.std(cnt):.1f} (largest {max(cnt)})")
