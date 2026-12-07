"""Follow-up to first_rune_avoid.py: odd-sum words up to five text words apart, first runes.
(1) by length difference (second minus first) -4..+4: agreements / pairs, flat expectation;
(2) the difference of the two first runes mod 29 for equal-length pairs, by distance 1..5: flat
    apart from the missing zero, or a preferred step?
(3) the same question from the side of parity: among ALL equal-length pairs up to five words
    apart that begin with the same rune, how are the parity classes split, and how for pairs
    that agree at place 1, 2, 3 or at the last rune (control)?
(4) is it the index sum or something simpler: split by the parity of the first rune's index,
    of the last rune, and of the sum of the runes after the first."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
N = 29
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); ws = np.add.reduceat(c, first); beta = ws % 2
f0 = c[first]; last = c[first + L - 1]
K = 5
print("(1) odd-odd pairs up to 5 text words apart, first runes, by length difference:")
for dl in range(-4, 5):
    e = n = 0
    for d in range(1, K + 1):
        a = np.arange(nw - d); b = a + d; m = (beta[a] == 1) & (beta[b] == 1) & (L[b] - L[a] == dl)
        e += (f0[a] == f0[b])[m].sum(); n += m.sum()
    print(f"     {dl:+d}: {e} / {n}  (flat {n / N:.1f})")
print("(2) odd-odd equal-length pairs: difference of the first runes mod 29, by distance")
allh = np.zeros(N)
for d in range(1, K + 1):
    a = np.arange(nw - d); b = a + d; m = (beta[a] == 1) & (beta[b] == 1) & (L[b] == L[a])
    h = np.bincount((f0[b] - f0[a])[m] % N, minlength=N); allh += h
    print(f"     distance {d}: " + " ".join(str(v) for v in h))
e = allh[1:].sum() / 28
print(f"     all: " + " ".join(str(int(v)) for v in allh) + f";  chi-square of the 28 non-zero differences {((allh[1:] - e) ** 2 / e).sum():.1f} (27 df)")
print("(3) equal-length pairs up to 5 words apart that agree at a place: even-even / even-odd / odd-odd (independent parity would give 1 : 2 : 1)")
def col(place):
    out = np.full(nw, -1)
    for q in range(nw):
        if place == "last": out[q] = last[q]
        elif L[q] > place: out[q] = c[first[q] + place]
    return out
for place in (0, 1, 2, 3, "last"):
    v = col(place); cnt = [0, 0, 0]; tot = [0, 0, 0]
    for d in range(1, K + 1):
        a = np.arange(nw - d); b = a + d; m = (L[a] == L[b]) & (v[a] >= 0) & (v[b] >= 0); e = m & (v[a] == v[b])
        k = beta[a] + beta[b]
        for x in range(3): cnt[x] += (e & (k == x)).sum(); tot[x] += (m & (k == x)).sum()
    print(f"     place {place}: {cnt[0]} / {cnt[1]} / {cnt[2]}   of pairs {tot[0]} / {tot[1]} / {tot[2]}")
print("(4) other two-way splits of the words, same statistic at place 0 (both in class 0 / mixed / both in class 1):")
rest = (ws - f0) % 2
for name, cls in (("index sum", beta), ("first rune index", f0 % 2), ("last rune index", last % 2), ("sum of the runes after the first", rest), ("word length", L % 2), ("word number", np.arange(nw) % 2)):
    cnt = [0, 0, 0]; tot = [0, 0, 0]
    for d in range(1, K + 1):
        a = np.arange(nw - d); b = a + d; m = (L[a] == L[b]); e = m & (f0[a] == f0[b]); k = cls[a] + cls[b]
        for x in range(3): cnt[x] += (e & (k == x)).sum(); tot[x] += (m & (k == x)).sum()
    print(f"     {name:34s}: {cnt[0]} / {cnt[1]} / {cnt[2]}   of pairs {tot[0]} / {tot[1]} / {tot[2]}")
