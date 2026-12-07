"""Joint reading of the two in-word laws.  If (a) in even-sum words the alphabet at place j + 5 is
the alphabet at place j (echo) and (b) in every word the alphabet at place j + 6 is g applied to
the alphabet at place j (g(x) = 24 - 2x), then in an even-sum word of length L = 7..10 the places
0..L-6 carry g^0, g^1, ... and places 5.. repeat them: exponent e_j = j for j <= L - 6,
e_j = e_(j-5) for j >= 5.  Any two determined places i < j must then obey
c_j = g^(e_j - e_i)(c_i) wherever the plaintext repeats a rune (English: about 6 % at distances
3, 4, 7, 8, 9).  Pairs at distance 5 and 6 are the input and left out; distances 1 and 2 too
(English repeats there are rarer than chance).  Count against chance, even-sum words (prediction)
and odd-sum words (no prediction); null: runes shuffled inside each word (2,000)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
N = 29
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); ws = np.add.reduceat(c, first); beta = ws % 2
rng = np.random.default_rng(6)


def expo(l):
    e = {}
    for j in range(l - 5): e[j] = j
    for j in range(5, l):
        if j - 5 in e: e[j] = e[j - 5]
    return e


PAIRS = {l: [(i, j, expo(l)[j] - expo(l)[i]) for i in expo(l) for j in expo(l) if j - i in (3, 4, 7, 8, 9)] for l in range(7, 11)}
print("pairs per word: " + ", ".join(f"L {l}: {len(PAIRS[l])}" for l in PAIRS))
MULT = {d: pow(27, d % 28, N) for d in range(-10, 11)}


def count(cc, cls, bylag=False):
    h = t = 0; bl = {}
    for q in np.flatnonzero((beta == cls) & (L >= 7) & (L <= 10)):
        x = cc[first[q]:first[q] + L[q]]
        for i, j, d in PAIRS[L[q]]:
            ok = (8 + MULT[d] * (x[i] - 8)) % N == x[j]; h += ok; t += 1
            if bylag: a = bl.setdefault((j - i, d), [0, 0]); a[0] += ok; a[1] += 1
    return (h, t, bl) if bylag else (h, t)


for cls, nm in ((0, "even-sum words (prediction: about 6 %)"), (1, "odd-sum words (no prediction)")):
    h, t, bl = count(c, cls, True); nul = []
    for _ in range(2000):
        cc = c.copy()
        for q in np.flatnonzero((beta == cls) & (L >= 7) & (L <= 10)): cc[first[q]:first[q] + L[q]] = rng.permutation(c[first[q]:first[q] + L[q]])
        nul.append(count(cc, cls)[0])
    nul = np.array(nul)
    print(f"{nm}: {h} of {t} ({100 * h / t:.2f} %; flat chance {t / N:.1f}); shuffled inside words {nul.mean():.1f} +- {nul.std():.1f} (z {(h - nul.mean()) / nul.std():+.2f}); if the reading held, about {0.063 * t:.0f}")
    print("   by (distance, power of g): " + ", ".join(f"({k[0]}, {k[1]:+d}): {v[0]}/{v[1]}" for k, v in sorted(bl.items())))
# the two input laws in the same words, as a check of power
for cls, nm in ((0, "even"), (1, "odd")):
    e5 = t5 = e6 = t6 = 0
    for q in np.flatnonzero((beta == cls) & (L >= 7) & (L <= 10)):
        x = c[first[q]:first[q] + L[q]]
        e5 += int((x[5:] == x[:-5]).sum()); t5 += L[q] - 5; e6 += int(((x[6:] + 2 * x[:-6]) % N == 24).sum()); t6 += L[q] - 6
    print(f"input laws in {nm}-sum words of 7-10 runes: echo {e5}/{t5} ({100 * e5 / t5:.1f} %), lag-6 law {e6}/{t6} ({100 * e6 / t6:.1f} %)")
