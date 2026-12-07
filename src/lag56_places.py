"""Scope of the distance laws.  Law D(d): c_j = g^(d-5)(c_i) for two runes of a word d = j - i
apart (g(x) = 24 - 2x; d = 5 is the echo, d = 6 the lag-6 law, d = 4 and 3 were predicted by the
joint reading and found for pairs straddling place 5).  Hits / pairs for every place pair (i, j),
d = 2..8, all word lengths pooled, even-sum and odd-sum words; then by word length for the
straddling pairs of d = 3 and 4."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
N = 29
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); ws = np.add.reduceat(c, first); beta = ws % 2
MULT = {d: pow(27, d % 28, N) for d in range(-10, 11)}
H = {}; BL = {}
for q in range(nw):
    l = int(L[q]); x = c[first[q]:first[q] + l]
    for i in range(l):
        for j in range(i + 2, min(l, i + 9)):
            d = j - i; ok = (8 + MULT[d - 5] * (x[i] - 8)) % N == x[j]
            a = H.setdefault((int(beta[q]), d, i), [0, 0]); a[0] += ok; a[1] += 1
            if d in (3, 4) and i < 5 <= j: b = BL.setdefault((int(beta[q]), d, min(l, 12)), [0, 0]); b[0] += ok; b[1] += 1
for cls, nm in ((0, "EVEN-sum words"), (1, "ODD-sum words")):
    print(nm + "  (rows: distance d and the law's power of g; columns: place i of the earlier rune; hits/pairs, * = pair straddles place 5)")
    for d in range(2, 9):
        cells = []
        for i in range(0, 8):
            if (cls, d, i) in H:
                h, t = H[(cls, d, i)]; cells.append(f"{h:3d}/{t:<4d}{'*' if i < 5 <= i + d else ' '}")
        tot = [sum(H[(cls, d, i)][k] for i in range(20) if (cls, d, i) in H) for k in (0, 1)]
        print(f"   d={d} g^{d - 5:+d}: " + " ".join(cells) + f"   all {tot[0]}/{tot[1]} (chance {tot[1] / N:.1f}, z {(tot[0] - tot[1] / N) / np.sqrt(tot[1] / N * 28 / 29):+.2f})")
    for d in (3, 4):
        print(f"   straddling pairs, d={d}, by word length: " + ", ".join(f"L{l if l < 12 else '12+'}: {BL[(cls, d, l)][0]}/{BL[(cls, d, l)][1]}" for l in range(6, 13) if (cls, d, l) in BL))
