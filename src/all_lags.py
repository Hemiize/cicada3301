"""The repeated pair D-J-U B-E-I stands 6,395 runes (5 x 1,279) and 1,432 words apart.  If a key
repeated at that distance, or at any other, runes that far apart would coincide like text.
(1) Coincidences of runes at every distance d = 1..12,900 in the rune stream; (2) for every
period P up to 6,500 the coincidences summed over all multiples of P; (3) the same by words:
runes at the same place of two words D words apart, D = 1..2,890, for all words, even-sum words
(distance counted in all words and in even-sum words) and odd-sum words.  z against the flat
chance 1/29; the largest z of each scan is compared with what the number of looks allows."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
N = 29
Ly = CK.layout(); c = Ly["c"].astype(int); n = len(c); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); ws = np.add.reduceat(c, first); beta = ws % 2


def autoc(x, valid=None):
    """A[d] = number of i with x[i] == x[i+d] (and both valid), V[d] = number of valid pairs."""
    m = len(x); size = 1 << int(np.ceil(np.log2(2 * m)))
    A = np.zeros(m)
    for r in range(N):
        f = np.fft.rfft((x == r).astype(float), size); A += np.fft.irfft(f * np.conj(f), size)[:m]
    if valid is None: V = (m - np.arange(m)).astype(float)
    else:
        f = np.fft.rfft(valid.astype(float), size); V = np.fft.irfft(f * np.conj(f), size)[:m]
    return np.rint(A), np.rint(V)


A, V = autoc(c)
d = np.arange(n); ok = V > 300
z = np.where(ok, (A - V / N) / np.sqrt(np.maximum(V, 1) / N * (1 - 1 / N)), 0); z[0] = 0
top = np.argsort(-z)[:8]
print(f"(1) rune stream, distances 1..{int(ok.sum())}: largest z " + ", ".join(f"{z[i]:+.2f} at {i}" for i in top) + f"; expected largest of {int(ok.sum())} looks about {np.sqrt(2 * np.log(ok.sum())):.2f}")
print(f"    distance 6,395: {int(A[6395])} of {int(V[6395])} (z {z[6395]:+.2f}); 1,279: {int(A[1279])} of {int(V[1279])} (z {z[1279]:+.2f})")
res = []
for P in range(2, 6501):
    m = np.arange(P, n, P); m = m[V[m] > 0]; a = A[m].sum(); v = V[m].sum(); res.append((a - v / N) / np.sqrt(v / N * (1 - 1 / N)))
res = np.array(res); top = np.argsort(-res)[:8]
print("(2) periods 2..6,500 (all multiples summed): largest z " + ", ".join(f"{res[i]:+.2f} at {i + 2}" for i in top) + f"; expected largest about {np.sqrt(2 * np.log(len(res))):.2f}")
print(f"    period 1,279: z {res[1279 - 2]:+.2f}; 6,395: z {res[6395 - 2]:+.2f}; 5: z {res[3]:+.2f}")
# (3) by words, same place
M = 8
def wordscan(sel, label):
    ix = np.flatnonzero(sel); m = len(ix); tot = np.zeros(m); val = np.zeros(m)
    for p in range(M):
        x = np.full(m, -1); has = L[ix] > p; x[has] = c[first[ix[has]] + p]
        size = 1 << int(np.ceil(np.log2(2 * m)))
        for r in range(N):
            f = np.fft.rfft((x == r).astype(float), size); tot += np.fft.irfft(f * np.conj(f), size)[:m]
        f = np.fft.rfft(has.astype(float), size); val += np.fft.irfft(f * np.conj(f), size)[:m]
    tot = np.rint(tot); val = np.rint(val); okk = val > 300
    zz = np.where(okk, (tot - val / N) / np.sqrt(np.maximum(val, 1) / N * (1 - 1 / N)), 0); zz[0] = 0
    top = np.argsort(-zz)[:6]
    print(f"(3) {label}: distances 1..{int(okk.sum())}: largest z " + ", ".join(f"{zz[i]:+.2f} at {i}" for i in top) + f"; expected largest about {np.sqrt(2 * np.log(max(okk.sum(), 2))):.2f}")
    return zz, tot, val
zz, tot, val = wordscan(np.ones(nw, bool), "all words, same place, by distance in words")
print(f"    distance 1,432 words: {int(tot[1432])} of {int(val[1432])} (z {zz[1432]:+.2f})")
ze, te, ve = wordscan(beta == 0, "even-sum words, distance counted in even-sum words")
zo, to, vo = wordscan(beta == 1, "odd-sum words, distance counted in odd-sum words")
print(f"    the pair is {int((beta[:2894] == 1).sum() - (beta[:1462] == 1).sum())} odd-sum words apart: {int(to[(beta[1462:2894] == 1).sum()])} of {int(vo[(beta[1462:2894] == 1).sum()])} (z {zo[(beta[1462:2894] == 1).sum()]:+.2f})")
# periods in words
for nm, zz_, t_, v_ in (("all words", zz, tot, val), ("even-sum words", ze, te, ve), ("odd-sum words", zo, to, vo)):
    m = len(t_); r = []
    for P in range(2, m // 2):
        k = np.arange(P, m, P); a = t_[k].sum(); v = v_[k].sum(); r.append((a - v / N) / np.sqrt(v / N * (1 - 1 / N)))
    r = np.array(r); top = np.argsort(-r)[:5]
    print(f"    periods in {nm}: largest z " + ", ".join(f"{r[i]:+.2f} at {i + 2}" for i in top) + f"; expected largest about {np.sqrt(2 * np.log(len(r))):.2f}")
